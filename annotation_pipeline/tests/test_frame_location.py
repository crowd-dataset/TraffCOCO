"""Checks for the frame -> city/country lookup from mapping.csv."""

from annotation_pipeline.pipeline.frame_location import FrameLocations, parse_frame_name

MAPPING = (
    "id,locality,locality_aka,state,country,iso3,continent,videos,time_of_day,start_time,end_time\n"
    '1,Toronto,[],ON,Canada,CAN,North America,"[_e0RQL7NJZg,ZCvpq5VklP0]","[[0],[0,1]]",'
    '"[[10],[0,500]]","[[90],[50,900]]"\n'
    '2,London,[],ON,Canada,CAN,North America,"[ZCvpq5VklP0]","[[0]]","[[100]]","[[340]]"\n'
    '3,Volsk,[],Saratov oblast,Russia,RUS,Europe,"[-3pa_-mGghI]","[[1]]","[[0]]","[[60]]"\n'
)


def _locations(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text(MAPPING, encoding="utf-8")
    return FrameLocations(path)


def test_parse_frame_name_keeps_underscores_in_the_video_id():
    assert parse_frame_name("-3pa_-mGghI_75.png") == ("-3pa_-mGghI", 75)
    assert parse_frame_name("_e0RQL7NJZg_40.png") == ("_e0RQL7NJZg", 40)
    assert parse_frame_name("frankfurt_000000_000294_leftImg8bit.png") is None


def test_the_second_picks_the_city_of_a_video_filmed_in_two(tmp_path):
    f = _locations(tmp_path)
    assert f.lookup("ZCvpq5VklP0_30.png")["city"] == "Toronto"
    assert f.lookup("ZCvpq5VklP0_200.png")["city"] == "London"
    assert f.lookup("ZCvpq5VklP0_600.png")["time_of_day"] == "night"
    shared = f.lookup("ZCvpq5VklP0_99999.png")  # outside every range: what both rows share
    assert "city" not in shared and shared["country"] == "Canada"


def test_single_city_video_and_unknown_frames(tmp_path):
    f = _locations(tmp_path)
    r = f.lookup("-3pa_-mGghI_75.png")  # outside the range, but the video has one city only
    assert (r["city"], r["iso3"], r["video_id"], r["second"]) == ("Volsk", "RUS", "-3pa_-mGghI", 75)
    assert "time_of_day" not in r
    assert f.lookup("_e0RQL7NJZg_40.png")["time_of_day"] == "day"
    assert f.lookup("notinmapping_5.png") is None
    assert f.lookup("frankfurt_000000_000294_leftImg8bit.png") is None


def test_channel_of_each_video_when_the_mapping_has_channels(tmp_path):
    path = tmp_path / "mapping.csv"
    path.write_text(
        "id,locality,state,country,iso3,continent,videos,time_of_day,start_time,end_time,channel\n"
        '1,Toronto,ON,Canada,CAN,North America,"[_e0RQL7NJZg,ZCvpq5VklP0]","[[0],[0]]","[[10],[0]]","[[90],[50]]",'
        '"[UCaaa,UCbbb]"\n'
        '2,Volsk,,Russia,RUS,Europe,"[-3pa_-mGghI]","[[1]]","[[0]]","[[60]]","[None]"\n',
        encoding="utf-8",
    )
    locations = FrameLocations(path)
    assert locations.channel_of == {"_e0RQL7NJZg": "UCaaa", "ZCvpq5VklP0": "UCbbb", "-3pa_-mGghI": "None"}


def test_no_channel_column_gives_no_channels(tmp_path):
    assert _locations(tmp_path).channel_of == {}
