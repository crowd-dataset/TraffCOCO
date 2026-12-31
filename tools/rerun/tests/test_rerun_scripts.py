"""The four scripts of the rerun harness, without a GPU: setup.sh builds folders from a stand-in template,
run.sh runs a stand-in pipeline with tmux and curl replaced by stubs, score.sh scores a small export with the
real scorers, and watchdog.sh ends a stand-in process (Linux only).

Run with ``python3 -m unittest discover -s tools/rerun/tests`` (no pytest needed) or with pytest.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rerun_fakes as fakes  # noqa: E402

MARK = "rerun_setup.txt"
VLLM = "traffcoco-vllm"
OWNED = ".vllm_started_by_this_experiment"
SEG = f"{fakes.MODELS}/segmentation"


class Harness(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.env = fakes.make_env(self.root)
        self.tpl = fakes.make_template(self.root, self.env)
        self.exp = self.root / "traffcoco-x1-test-2026-12-05"
        self.exp.mkdir()
        fakes.write(self.exp / "keep/me.txt", "must stay")

    def tearDown(self):
        self.tmp.cleanup()

    def setup_sh(self, *args, **kwargs):
        return fakes.script("setup.sh", *args, **kwargs)

    def build(self, name: str, *args) -> Path:
        done = self.setup_sh(self.exp, name, "--code", self.tpl, *args)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return self.exp / name

    @staticmethod
    def names(folder: Path) -> list[str]:
        return sorted(p.name for p in folder.iterdir())


class Setup(Harness):
    def test_from_a_finished_folder_with_its_saved_work(self):
        before = fakes.tree(self.tpl)
        patch = '{"detector_proposals": {"enabled": false}, "num_images": 0}'
        done = self.setup_sh(self.exp, "run_a", "--code", self.tpl, "--cache", self.tpl, "--patch", patch)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        run = self.exp / "run_a"
        self.assertIn(f"setup.sh: {run} is ready", done.stdout)
        # the code and the links, but no results of the old run
        self.assertTrue((run / "main.py").is_file())
        self.assertEqual(os.readlink(run / ".venv"), str(self.env / ".venv"))
        self.assertTrue((run / SEG / "sam2_repo").is_symlink())
        self.assertEqual((run / fakes.MODELS / "signal_type/signal_type.pt").read_text(), "signal_type weights")
        self.assertEqual(self.names(run / "outputs"), ["locate_anything", "pipeline_cache", "scene_cache"])
        self.assertFalse((run / "run.log").exists())
        self.assertEqual(list(run.rglob("__pycache__")), [])
        # frames are hard links, saved work is a copy
        self.assertEqual(self.names(run / "random_frames"), ["a.png", "b.png", "c.jpg"])
        frame, saved = "random_frames/a.png", "outputs/pipeline_cache/a.json"
        self.assertEqual((run / frame).stat().st_ino, (self.tpl / frame).stat().st_ino)
        self.assertNotEqual((run / saved).stat().st_ino, (self.tpl / saved).stat().st_ino)
        # the config: only the patched keys changed
        config, old = json.loads((run / "config").read_text()), fakes.config(self.env)
        self.assertEqual(config["detector_proposals"], dict(old["detector_proposals"], enabled=False))
        self.assertEqual(config["num_images"], 0)
        patched = ("detector_proposals", "num_images")
        self.assertEqual({k: v for k, v in config.items() if k not in patched},
                         {k: v for k, v in old.items() if k not in patched})
        marker = (run / MARK).read_text()
        self.assertIn(f"code={self.tpl} (folder)\n", marker)
        self.assertIn("start_stage=annotation\n", marker)
        self.assertIn(f"patch={patch}\n", marker)
        # nothing was written into the folder the code and the saved work came from
        self.assertEqual(fakes.tree(self.tpl), before)

    def test_wrong_or_empty_arguments_do_nothing(self):
        (self.root / "elsewhere").mkdir()
        code = ["--code", self.tpl]
        cases = [
            [],
            [self.exp],
            [self.exp, ""],
            ["", "x", *code],
            [self.exp, "", *code, "--replace"],  # the old scripts deleted the whole experiment folder here
            [self.exp, "a/b", *code],
            [self.exp, "..", *code],
            [self.exp, "../elsewhere", *code, "--replace"],
            [self.exp, ".", *code, "--replace"],
            [self.exp, "x"],
            [self.exp, "x", "--code", ""],
            [self.exp, "x", "--code"],
            [self.exp, "x", "--code", self.root / "nothing"],
            [self.exp, "x", *code, "--patch", "not json"],
            [self.exp, "x", *code, "--patch", "[1]"],
            [self.exp, "x", *code, "--cache"],
            [self.exp, "x", *code, "--cache", self.root / "nothing"],
            [self.exp, "x", *code, "--cache", self.tpl, "--limit", "0"],
            [self.exp, "x", *code, "--cache", self.tpl, "--cache-parts", "pipeline_cache ../.."],
            [self.exp, "x", *code, "--cache", self.tpl, "--cache-parts", ".."],
            [self.exp, "x", *code, "--cached-only"],
            [self.exp, "x", *code, "--frames", ""],
            [self.exp, "x", *code, "--add", "nocolon"],
            [self.exp, "x", *code, "--add", f"{self.tpl / 'config'}:../outside"],
            [self.exp, "x", *code, "--surprise"],
            [self.exp, "x", *code, "--assets", self.tpl],
            [self.root / "no-such-experiment", "x", *code],
            ["/", "x", *code],
            [self.exp, "x", "--code", fakes.make_archive(self.root)],  # an archive needs --assets
        ]
        before = fakes.tree(self.root)
        for args in cases:
            done = self.setup_sh(*args)
            self.assertEqual(done.returncode, 2, f"{args}: {done.stdout}{done.stderr}")
            self.assertEqual(fakes.tree(self.root), before, args)

    def test_an_existing_folder_is_replaced_only_when_asked_and_only_if_setup_made_it(self):
        args = [self.exp, "run_a", "--code", self.tpl, "--cache", self.tpl]
        self.assertEqual(self.setup_sh(*args).returncode, 0)
        result = fakes.write(self.exp / "run_a/outputs/result.json", "a result")
        again = self.setup_sh(*args)
        self.assertEqual(again.returncode, 2)
        self.assertIn("exists already", again.stderr)
        self.assertTrue(result.exists())
        # its own saved work, frames or code cannot be the source of the new build: they would be deleted first
        run_a = self.exp / "run_a"
        for own in (["--code", self.tpl, "--cache", run_a], ["--code", run_a, "--cache", self.tpl],
                    ["--code", self.tpl, "--frames", run_a / "random_frames"],
                    ["--code", self.tpl, "--cache", self.tpl, "--config", run_a / "config"]):
            refused = self.setup_sh(self.exp, "run_a", *own, "--replace")
            self.assertEqual(refused.returncode, 2, refused.stderr)
            self.assertIn("the folder to build", refused.stderr)
            self.assertTrue(result.exists())
        replaced = self.setup_sh(*args, "--replace")
        self.assertEqual(replaced.returncode, 0, replaced.stderr)
        self.assertFalse(result.exists())
        # a folder this script did not make is never deleted
        refused = self.setup_sh(self.exp, "keep", "--code", self.tpl, "--replace")
        self.assertEqual(refused.returncode, 2)
        self.assertIn("was not made by this script", refused.stderr)
        self.assertEqual((self.exp / "keep/me.txt").read_text(), "must stay")
        os.symlink(self.tpl, self.exp / "link")
        self.assertEqual(self.setup_sh(self.exp, "link", "--code", self.tpl, "--replace").returncode, 2)
        self.assertTrue((self.tpl / "main.py").exists())

    def test_from_a_commit_archive_with_the_files_git_does_not_hold(self):
        archive = fakes.make_archive(self.root)
        before = fakes.tree(self.tpl)
        common = ["--code", archive, "--assets", self.tpl, "--cache", self.tpl]
        add = f"{self.env / 'two_wheeler.pt'}:{fakes.MODELS}/two_wheeler/two_wheeler.pt"
        done = self.setup_sh(self.exp, "b_00", *common, "--add", add)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        run = self.exp / "b_00"
        links = {".venv": ".venv", "_stub": "_stub", "secret": "secret", f"{SEG}/sam2_repo": "sam2_repo",
                 f"{SEG}/sam2.1_hiera_large.pt": "sam2.1_hiera_large.pt"}
        for link, target in links.items():  # straight to the target, not through the template
            self.assertEqual(os.readlink(run / link), str(self.env / target))
        for name in ("signal_type", "light_state"):
            checkpoint = run / fakes.MODELS / name / f"{name}.pt"
            self.assertFalse(checkpoint.is_symlink())
            self.assertEqual(checkpoint.read_text(), f"{name} weights")
        self.assertEqual((run / fakes.MODELS / "two_wheeler/two_wheeler.pt").read_text(), "two wheeler weights")
        self.assertEqual(json.loads((run / "config").read_text()), fakes.config(self.env))
        self.assertIn("classifier checkpoints: light_state.pt, signal_type.pt, two_wheeler.pt", done.stdout)
        self.assertIn(f"code={archive} (archive)\n", (run / MARK).read_text())
        self.assertEqual(fakes.tree(self.tpl), before)
        # without the third checkpoint the folder is built, but reported as not complete
        short = self.setup_sh(self.exp, "b_01", *common)
        self.assertEqual(short.returncode, 3)
        self.assertIn("two_wheeler/two_wheeler.pt is missing", short.stdout)
        self.assertIn("NOT complete", short.stderr)

    def test_choice_of_frames(self):
        frames = self.tpl / "random_frames"
        listed = fakes.write(self.root / "list.txt", "a\nc.jpg\nzzz\n")
        run = self.build("listed", "--frames", frames, "--frame-list", listed)
        self.assertEqual(self.names(run / "random_frames"), ["a.png", "c.jpg"])
        self.assertIn("start_stage=\n", (run / MARK).read_text())  # no saved work: from the beginning
        run = self.build("limited", "--frames", frames, "--limit", 1)
        self.assertEqual(self.names(run / "random_frames"), ["a.png"])
        run = self.build("cached", "--cache", self.tpl, "--cached-only")
        self.assertEqual(self.names(run / "random_frames"), ["a.png", "b.png"])
        run = self.build("staged", "--cache", self.tpl, "--cache-parts", "scene_cache,detector_proposals",
                         "--start-stage", "grounding")
        self.assertIn("start_stage=grounding\n", (run / MARK).read_text())
        self.assertEqual(self.names(run / "outputs"), ["detector_proposals", "scene_cache"])
        none = self.setup_sh(self.exp, "none", "--code", self.tpl)
        self.assertEqual(none.returncode, 3)  # no frames, and the config does not let the pipeline fetch any
        self.assertIn("nothing to label", none.stdout)

    def test_a_folder_that_would_fetch_weights_or_drop_frames_is_not_ready(self):
        args = [self.exp, "bad", "--code", self.tpl, "--cache", self.tpl, "--replace"]
        fewer = self.setup_sh(*args, "--patch", '{"num_images": 2}')
        self.assertEqual(fewer.returncode, 3)
        self.assertIn("num_images is 2 but there are 3 frames", fewer.stdout)
        bare = self.setup_sh(*args, "--patch", '{"detector_proposals": {"yolo_weights": "yolo26x.pt"}}')
        self.assertEqual(bare.returncode, 3)
        self.assertIn("a bare name makes Ultralytics download", bare.stdout)


class Run(Harness):
    def setUp(self):
        super().setUp()
        self.stubs, self.state = fakes.make_stubs(self.root)
        self.log = self.root / "vllm.log"
        self.shell = {"PATH": f"{self.stubs}{os.pathsep}{os.environ['PATH']}", "STUB_STATE": str(self.state),
                      "VLLM_BIN": "/nonexistent/vllm", "VLLM_LOG": str(self.log), "VLLM_WAIT": "1",
                      "RERUN_POLL": "0.05", "RERUN_QUEUE_POLL": "0.05", "TMUX_PANE": "", "STUB_OWN_SESSION": ""}
        for tool in ("tmux", "curl"):  # no test may reach the real tmux or a real server
            self.assertEqual(shutil.which(tool, path=self.shell["PATH"]), str(self.stubs / tool))
        self.build("r1", "--cache", self.tpl)
        self.build("r2", "--frames", self.tpl / "random_frames")
        self.started = f"vLLM started (tmux {VLLM}, log {self.log})"

    def run_sh(self, *args, **more):
        return fakes.script("run.sh", *args, env=dict(self.shell, **more))

    def in_own_session(self, *args):
        return self.run_sh(*args, TMUX_PANE="%7", STUB_OWN_SESSION="traffcoco-j1")

    def progress(self) -> list[str]:
        log = self.exp / "progress.log"
        return [line.split(" ", 2)[2] for line in log.read_text().splitlines()] if log.exists() else []

    def calls(self, *words: str) -> list[str]:
        lines = (self.state / "calls.log").read_text().splitlines()
        return [line for line in lines if line.startswith(tuple(f"tmux {word}" for word in words))]

    def session(self, name: str, stamp: str = "$50 1700000000"):
        fakes.write(self.state / "sessions" / name, stamp + "\n")

    def last(self, name: str) -> str:
        return (self.exp / name / "run.log").read_text().splitlines()[-1]

    def test_starts_the_server_runs_in_order_and_stops_it(self):
        done = self.run_sh(self.exp)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(self.progress(), ["run.sh begins: r1 r2", self.started, "vLLM up", "start r1",
                                           "end r1 EXIT 0", "start r2", "end r2 EXIT 0", "ALL DONE", "vLLM stopped"])
        # the server's command reaches tmux as one string, with the quotes of its JSON option
        self.assertEqual((self.state / f"new_{VLLM}.cmd").read_text(),
                         "HF_HUB_OFFLINE=1 /nonexistent/vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8011 "
                         "--max-model-len 16384 --limit-mm-per-prompt '{\"image\":1}' --gpu-memory-utilization 0.3 "
                         f"> {self.log} 2>&1")
        self.assertEqual(self.calls("kill-session"), [f"tmux kill-session -t ={VLLM}"])
        # the pipeline: in its folder, with the stubs on its path, offline, from the recorded stage
        r1, r2 = self.exp / "r1", self.exp / "r2"
        self.assertEqual((r1 / "fake_calls.txt").read_text(), f"{r1}|{r1}/_stub|1|main.py --start-stage annotation\n")
        self.assertEqual((r2 / "fake_calls.txt").read_text(), f"{r2}|{r2}/_stub|1|main.py\n")
        self.assertEqual((r1 / "run.log").read_text(), "pipeline log line\nEXIT 0\n")
        self.assertFalse((self.exp / OWNED).exists())
        self.assertFalse((self.exp / ".run_sh.pid").exists())

    def test_a_server_that_is_up_is_used_and_left_up(self):
        self.session(VLLM)
        fakes.write(self.state / "server_up")
        done = self.run_sh(self.exp, "r2", "r1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.progress(), [
            "run.sh begins: r2 r1", "vLLM up already (not started by this experiment: it will be left up)",
            "start r2", "end r2 EXIT 0", "start r1", "end r1 EXIT 0", "ALL DONE"])
        self.assertEqual(self.calls("new", "kill-session"), [])

    def test_the_server_stays_when_another_job_of_the_project_exists(self):
        for name in ("traffcoco-e0", "crowd_run", "traffcoco-j1", "traffcoco-j1-watchdog"):
            self.session(name)
        done = self.in_own_session(self.exp)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.progress()[-1], "vLLM left up: other traffcoco sessions exist (traffcoco-e0 )")
        self.assertEqual(self.calls("kill-session"), [])
        self.assertEqual(len(self.calls("new")), 1)
        self.assertTrue((self.exp / OWNED).exists())  # still known as ours, for a later start

    def test_own_session_watchdog_and_other_peoples_sessions_do_not_keep_the_server(self):
        sessions = ["crowd-push", "crowd_run", "traffcoco-j1", "traffcoco-j1-watchdog"]
        for name in sessions:
            self.session(name)
        for run in ("r1", "r2"):
            fakes.write(self.exp / run / "run.log", "an earlier try\nEXIT 1\n")
        done = self.in_own_session(self.exp)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.progress()[-1], "vLLM stopped")
        self.assertEqual(self.calls("kill-session"), [f"tmux kill-session -t ={VLLM}"])  # and no other session
        self.assertEqual(self.names(self.state / "sessions"), sessions)

    def test_a_second_start_skips_finished_folders_and_repeats_failed_ones(self):
        fakes.write(self.exp / "r1/fake_rc", "1")
        first = self.run_sh(self.exp)
        self.assertEqual(first.returncode, 1)
        self.assertEqual((self.last("r1"), self.last("r2")), ("EXIT 1", "EXIT 0"))
        (self.exp / "r1/fake_rc").unlink()
        second = self.run_sh(self.exp)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(self.progress()[-7:], ["run.sh begins: r1 r2", self.started, "vLLM up", "start r1",
                                                "end r1 EXIT 0", "ALL DONE", "vLLM stopped"])
        self.assertEqual(len((self.exp / "r1/fake_calls.txt").read_text().splitlines()), 2)
        self.assertEqual(len((self.exp / "r2/fake_calls.txt").read_text().splitlines()), 1)
        self.assertEqual((self.exp / "r1/run.log.prev").read_text().splitlines()[-1], "EXIT 1")
        # everything finished: a third start runs nothing and does not touch the server
        calls = (self.state / "calls.log").read_text()
        third = self.run_sh(self.exp)
        self.assertEqual(third.returncode, 0)
        self.assertEqual(self.progress()[-2:], ["run.sh begins: r1 r2", "ALL DONE"])
        self.assertEqual((self.state / "calls.log").read_text(), calls)

    def test_a_logged_stage_failure_counts_as_failed(self):
        fakes.write(self.exp / "r1/fake_say", "2026-12-05 - ERROR - __main__ - Final SAM 2 segmentation failed: x\n")
        done = self.run_sh(self.exp)
        self.assertEqual(done.returncode, 1)
        self.assertEqual((self.last("r1"), self.last("r2")), ("EXIT 98", "EXIT 0"))
        self.assertIn("end r1 EXIT 98", self.progress())

    def test_a_folder_that_lost_a_checkpoint_is_not_run(self):
        (self.exp / "r1" / fakes.MODELS / "signal_type/signal_type.pt").unlink()
        done = self.run_sh(self.exp)
        self.assertEqual(done.returncode, 1)
        self.assertEqual((self.last("r1"), self.last("r2")), ("EXIT 97", "EXIT 0"))
        self.assertIn("signal_type step would be skipped silently", (self.exp / "r1/run.log").read_text())
        self.assertFalse((self.exp / "r1/fake_calls.txt").exists())

    def test_wrong_arguments_start_nothing(self):
        (self.exp / "r3").mkdir()
        fakes.write(self.exp / "r4" / MARK, "made_by=tools/rerun/setup.sh\n")  # setup.sh did not finish
        cases = [
            [],
            [""],
            [self.root / "nothing"],
            [self.exp, "nosuch"],
            [self.exp, "r1", "keep"],  # a folder that setup.sh did not make
            [self.exp, "r3"],
            [self.exp, "r4"],
            [self.exp, "../tpl"],
            [self.exp, "--wait-for"],
            [self.exp, "--wait-for", "traffcoco-j1"],  # its own session
            [self.exp, "--surprise"],
            [self.exp, "r1", ""],
        ]
        for args in cases:
            done = self.in_own_session(*args)
            self.assertEqual(done.returncode, 2, f"{args}: {done.stdout}{done.stderr}")
        self.assertEqual(self.progress(), [])
        self.assertEqual(self.calls("new", "kill-session"), [])
        self.assertFalse((self.exp / "r1/run.log").exists())

    def test_waits_for_the_jobs_before_it(self):
        for name, looks in (("traffcoco-c10", "3"), ("traffcoco-e0", "6")):
            self.session(name)
            fakes.write(self.state / f"countdown_{name}", looks)
        done = self.run_sh(self.exp, "--wait-for", "traffcoco-c10", "--wait-for", "traffcoco-e0", "--no-vllm", "r1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.progress(), ["waiting for tmux traffcoco-c10 traffcoco-e0 to end", "run.sh begins: r1",
                                           "start r1", "end r1 EXIT 0", "ALL DONE"])
        self.assertEqual(self.names(self.state / "sessions"), [])
        self.assertNotIn("curl", (self.state / "calls.log").read_text())  # --no-vllm: the server is not even asked
        self.assertEqual(self.calls("new", "kill-session"), [])

    def test_a_server_that_never_answers_stops_the_queue(self):
        fakes.write(self.state / "server_never_up")
        done = self.run_sh(self.exp)
        self.assertEqual(done.returncode, 1)
        self.assertEqual(self.progress()[2:], [f"vLLM did not answer within 1 s (see {self.log})", "vLLM stopped",
                                               "STOPPED: no VLM server, nothing was run"])
        self.assertFalse((self.exp / "r1/run.log").exists())

    def test_a_server_that_dies_while_starting_gets_new_starts(self):
        fakes.write(self.state / "server_dies", "2")
        fakes.write(self.log, "first start\n")
        done = self.run_sh(self.exp, VLLM_RETRY_WAIT="0")
        self.assertEqual(done.returncode, 0, done.stderr)
        news = [line for line in self.progress() if line.startswith("vLLM new start")]
        self.assertEqual(len(news), 2)
        self.assertFalse(any(line.startswith("STOP") for line in self.progress()))
        self.assertEqual(self.progress()[-1], "vLLM stopped")
        self.assertEqual(len(self.calls("new")), 3)
        self.assertTrue(Path(f"{self.log}.try1").exists())

    def test_a_server_that_keeps_dying_stops_after_the_last_new_start(self):
        fakes.write(self.state / "server_dies", "9")
        done = self.run_sh(self.exp, VLLM_RETRY_WAIT="0", VLLM_RETRIES="2")
        self.assertEqual(done.returncode, 1)
        lines = self.progress()
        self.assertEqual(len([line for line in lines if line.startswith("vLLM new start")]), 2)
        stopped = "STOPPED: no VLM server, nothing was run"
        self.assertEqual([line for line in lines if line.startswith("STOP")], [stopped])
        self.assertEqual(lines[-1], stopped)
        self.assertEqual(len(self.calls("new")), 3)
        self.assertFalse((self.exp / "r1/run.log").exists())

    def test_the_server_started_by_an_interrupted_start_is_still_ours(self):
        self.session(VLLM, "$7 1700000007")
        fakes.write(self.state / "server_up")
        fakes.write(self.exp / OWNED, "$7 1700000007\n")
        done = self.run_sh(self.exp)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.progress()[1], "vLLM up (started by an earlier start of this experiment)")
        self.assertEqual(self.progress()[-1], "vLLM stopped")
        self.assertEqual(self.calls("new"), [])

    def test_a_server_someone_else_restarted_is_not_ours(self):
        self.session(VLLM, "$9 1700000999")
        fakes.write(self.state / "server_up")
        fakes.write(self.exp / OWNED, "$7 1700000007\n")
        done = self.run_sh(self.exp)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.progress()[-1], "ALL DONE")
        self.assertEqual(self.calls("kill-session"), [])
        self.assertFalse((self.exp / OWNED).exists())

    def test_only_one_run_sh_per_experiment(self):
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "run.sh"])
        try:
            fakes.write(self.exp / ".run_sh.pid", f"{other.pid}\n")
            done = self.run_sh(self.exp)
            self.assertEqual(done.returncode, 2)
            self.assertIn("already runs", done.stderr)
            self.assertEqual(self.progress(), [])
        finally:
            other.kill()
            other.wait()
        self.assertEqual(self.run_sh(self.exp, "--no-vllm").returncode, 0)  # a stale lock does not block


class Score(Harness):
    def setUp(self):
        super().setUp()
        self.frames = ["cam__d1__0001", "cam__d1__0002", "cam__d2__0001", "cam__d2__0002"]
        self.finish(self.build("s1", "--cache", self.tpl), self.frames)
        car, light = [100, 100, 200, 200], [300, 100, 340, 180]
        gt = {f: {"width": 1920, "height": 1080, "boxes": [{"group": "car", "name": "car", "bbox": car}]}
              for f in self.frames}
        gt[self.frames[0]]["boxes"].append({"group": "traffic_light", "name": "traffic light", "bbox": light})
        gt["cam__d3__0001"] = {"width": 1920, "height": 1080, "boxes": []}
        self.gt = fakes.write(self.root / "gt.json", json.dumps(gt))
        ref = {f: [{"group": "car", "bbox": car}] for f in self.frames + ["cam__d3__0001"]}
        ref[self.frames[0]].append({"group": "ped_bike_signal", "bbox": light})
        ref[self.frames[3]] = [{"group": "car", "bbox": [900, 100, 1000, 200]}]  # the reference misses this car
        self.ref = fakes.write(self.root / "ref.json", json.dumps(ref))
        self.idd = ["--gt", self.gt, "--ref", self.ref, "--idd", "--n", 200]

    @staticmethod
    def finish(run: Path, frames: list[str]):
        """Give a run folder the export of a finished run: a car in every frame, a pedestrian signal in the first.
        Export boxes are x, y, width, height."""
        images = [{"id": i, "file_name": f"{name}.jpg"} for i, name in enumerate(frames)]
        boxes = [{"image_id": i, "category_id": 1, "bbox": [100, 100, 100, 100]} for i in range(len(frames))]
        boxes.append({"image_id": 0, "category_id": 2, "bbox": [300, 100, 40, 80]})
        export = {"images": images, "annotations": boxes,
                  "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "pedestrian signal"}]}
        fakes.write(run / "outputs/COCO_FORMAT/annotations/instances_final.json", json.dumps(export))
        fakes.write(run / "run.log", "log\nEXIT 0\n")

    def score_sh(self, *args):
        return fakes.script("score.sh", *args, cwd=self.root)

    def test_against_a_reference_with_the_idd_options(self):
        before = fakes.tree(self.exp / "s1")
        done = self.score_sh(self.exp, "idd", *self.idd, "s1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        lines = done.stdout.splitlines()
        self.assertEqual(lines[:3], ["idd: 4 frames scored (this run has 4, the reference 5, the ground truth 5)",
                                     "== idd, objects >= 24 px: the reference, this run",
                                     "4 images, 200 resamples, min side 24.0"])
        self.assertTrue(lines[3].startswith("groups/idd_ref.json: F1 0.800 ["), lines[3])
        self.assertTrue(lines[4].startswith("groups/idd_run.json: F1 1.000 [1.000, 1.000]  first minus this -0.200 ["))
        self.assertEqual(lines[5], "== idd, objects >= 0 px: the reference, this run")
        self.assertEqual(lines[9:12], ["== idd, per group, objects >= 24 px (precision/recall)", "-- ref",
                                       "4 imgs min_side 24.0: P 80.0% R 80.0% F1 0.800  (TP 4 FP 1 FN 1)"])
        self.assertEqual(lines[13:16], ["-- run", "4 imgs min_side 24.0: P 100.0% R 100.0% F1 1.000  (TP 5 FP 0 FN 0)",
                                        "  car 100%/100%  traffic_light 100%/100%"])
        self.assertIn("== idd, per group, objects >= 0 px (precision/recall)", lines)
        written = ["idd_bootstrap_0.txt", "idd_bootstrap_24.txt", "idd_frames.txt", "idd_ref.json", "idd_run.json",
                   "s1.json"]
        self.assertEqual(self.names(self.exp / "groups"), written)
        self.assertEqual(fakes.tree(self.exp / "s1"), before)  # the run folder is only read

    def test_without_the_idd_options_the_numbers_are_wrong(self):
        done = self.score_sh(self.exp, "plain", "--gt", self.gt, "--n", 200, "s1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("== plain, objects >= 24 px: this run\n4 images, 200 resamples, min side 24.0\n"
                      "groups/plain_run.json: F1 0.800 [", done.stdout)
        self.assertNotIn("first minus this", done.stdout)
        self.assertNotIn("-- ref", done.stdout)

    def test_same_as_the_reference_or_not(self):
        differs = self.score_sh(self.exp, "a", *self.idd, "--same-within", "0.01", "s1")
        self.assertEqual(differs.returncode, 1)
        self.assertIn("CHECK a, objects >= 24 px: FAIL (first minus this -0.200 [", differs.stdout)
        own = self.exp / "groups/a_run.json"
        same = self.score_sh(self.exp, "b", "--gt", self.gt, "--ref", own, "--idd", "--n", 200,
                             "--same-within", "0.01", "--also", f"{self.ref}@0.3", "s1")
        self.assertEqual(same.returncode, 0, same.stdout + same.stderr)
        self.assertIn("CHECK b, objects >= 24 px: PASS (first minus this +0.000 [+0.000, +0.000]; "
                      "rule: F1 difference at most 0.01 and its interval includes 0)", same.stdout)
        self.assertIn(f"{self.ref}@0.3: F1 0.800", same.stdout)  # the extra file is scored, but not judged

    def test_drives_resampled_together(self):
        done = self.score_sh(self.exp, "c", *self.idd, "--cluster-regex", "__(.+)__", "s1")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("4 images in 2 clusters (__(.+)__), 200 resamples of clusters, min side 24.0", done.stdout)

    def test_unfinished_folders_are_left_out_and_reported(self):
        fakes.write(self.build("s2", "--cache", self.tpl) / "run.log", "log\nEXIT 98\n")
        done = self.score_sh(self.exp, "d", "--gt", self.gt, "--idd", "--n", 100, "s1", "s2")
        self.assertEqual(done.returncode, 4)
        self.assertIn(f"LEFT OUT: {self.exp / 's2'} has not ended with EXIT 0", done.stdout)
        self.assertIn("groups/d_run.json: F1 1.000", done.stdout)
        only = self.score_sh(self.exp, "e", "--gt", self.gt, "s2")
        self.assertEqual(only.returncode, 4)

    def test_a_finished_folder_elsewhere_is_read_and_not_written(self):
        elsewhere = self.root / "other-experiment/i_03"
        self.finish(elsewhere, self.frames[:2])
        shutil.copytree(self.exp / "s1" / fakes.MODELS / "ontology", elsewhere / fakes.MODELS / "ontology")
        before = fakes.tree(self.root / "other-experiment")
        done = self.score_sh(self.exp, "f", *self.idd, elsewhere)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual(done.stdout.splitlines()[0],
                         "f: 2 frames scored (this run has 2, the reference 5, the ground truth 5)")
        self.assertEqual(fakes.tree(self.root / "other-experiment"), before)
        self.assertTrue((self.exp / "groups/i_03.json").exists())

    def test_wrong_arguments(self):
        (self.exp / "x_run").mkdir()  # its group file would be the merged file of label x
        (self.root / "far/s1").mkdir(parents=True)  # a second folder named s1
        gt = ["--gt", self.gt]
        cases = [
            [],
            [self.exp],
            [self.exp, ""],
            [self.exp, "x"],
            [self.exp, "x", *gt],
            [self.exp, "x", "--gt", "", "s1"],
            [self.exp, "x", *gt, "nosuch"],
            [self.exp, "a/b", *gt, "s1"],
            [self.exp, "x", *gt, "--same-within", "0.01", "s1"],  # nothing to be the same as
            [self.exp, "x", *gt, "--ref", self.root / "nothing.json", "s1"],
            [self.exp, "x", *gt, "--n", "many", "s1"],
            [self.exp, "x", *gt, "x_run"],
            [self.exp, "x", *gt, "s1", self.root / "far/s1"],
            [self.exp, "x", *gt, "--eval", self.root, "s1"],
        ]
        for args in cases:
            done = self.score_sh(*args)
            self.assertEqual(done.returncode, 2, f"{args}: {done.stdout}{done.stderr}")
        self.assertFalse((self.exp / "groups").exists())


@unittest.skipUnless(os.path.isdir("/proc/self"), "the watchdog needs /proc (Linux)")
class Watchdog(Harness):
    def setUp(self):
        super().setUp()
        self.procs = {}
        for name in ("w1", "w2"):
            run = self.exp / name
            fakes.write(run / "main.py", "import time\ntime.sleep(120)\n")
            (run / ".venv/bin").mkdir(parents=True)
            os.symlink(sys.executable, run / ".venv/bin/python")
            fakes.write(run / "run.log", "a log line\n")
            self.procs[name] = subprocess.Popen([".venv/bin/python", "main.py"], cwd=run)
        time.sleep(0.5)

    def tearDown(self):
        for proc in self.procs.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        super().tearDown()

    def silent_for(self, name: str, seconds: int):
        then = time.time() - seconds
        os.utime(self.exp / name / "run.log", (then, then))

    def watchdog(self, *args):
        return fakes.script("watchdog.sh", self.exp, "traffcoco-x1", "--limit", 50, "--once", *args)

    def alive(self) -> list[str]:
        time.sleep(0.5)
        return [name for name, proc in self.procs.items() if proc.poll() is None]

    def test_ends_only_the_stalled_pipeline_of_the_running_folder(self):
        fakes.write(self.exp / "progress.log", "2026-12-05 10:00:00 run.sh begins: w2 w1\n"
                    "2026-12-05 10:00:01 start w2\n2026-12-05 10:10:00 end w2 EXIT 0\n2026-12-05 10:10:00 start w1\n")
        self.silent_for("w2", 5000)  # stale, but w2 is not the folder that is running
        self.assertEqual(self.watchdog().stdout, "")
        self.assertEqual(self.alive(), ["w1", "w2"])  # w1's log is fresh
        self.silent_for("w1", 100)
        pid = self.procs["w1"].pid
        would = self.watchdog("--dry-run")
        self.assertRegex(would.stdout, rf"^would end pid {pid} with TERM: w1 silent for 10\d s\n$")
        self.assertEqual(self.alive(), ["w1", "w2"])
        done = self.watchdog()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.alive(), ["w2"])
        self.assertEqual(self.procs["w1"].returncode, -signal.SIGTERM)
        last = (self.exp / "progress.log").read_text().splitlines()[-1]
        self.assertRegex(last, rf"watchdog: w1 silent for 10\d s, ending pid {pid} \(TERM\)$")

    def test_nothing_running_nothing_ended(self):
        for name in ("w1", "w2"):
            self.silent_for(name, 5000)
        self.assertEqual(self.watchdog().returncode, 0)  # no progress.log yet
        fakes.write(self.exp / "progress.log", "2026-12-05 10:00:01 start w1\n2026-12-05 10:10:00 end w1 EXIT 0\n"
                    "2026-12-05 10:10:01 ALL DONE\n")
        self.assertEqual(self.watchdog().returncode, 0)
        self.assertEqual(self.alive(), ["w1", "w2"])

    def test_wrong_arguments(self):
        cases = ([], [self.exp], ["", "s"], [self.exp, ""], [self.exp, "s", "--limit", "soon"],
                 [self.root / "nothing", "s"], [self.exp, "s", "--surprise"])
        for args in cases:
            self.assertEqual(fakes.script("watchdog.sh", *args).returncode, 2, args)
        self.assertEqual(self.alive(), ["w1", "w2"])


if __name__ == "__main__":
    unittest.main()
