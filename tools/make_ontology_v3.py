"""
Build ``traffic_ontology_v3.json`` from ``traffic_ontology_v2.json``.

v2 has 416 fine classes. Half of them never appeared in 1,160 Mapillary
Vistas and 200 CROWD frames, several are the same object twice, signal
classes mix the device with its light state, many vehicle classes differ
only by country, and some are ground areas the surface masks already
label. v3 keeps every fine class the pipeline reasons with and adds one
level above it:

* ``box_classes``: 60 classes an exported box gets (COCO categories with
  fixed ids). Each lists the fine types it holds.
* ``classes``: the v2 fine classes, minus duplicates: the same object
  under two names, or the same sign with its text in another language
  (``stop_sign_cn`` is ``stop_sign``). Their names, synonyms and keywords
  move to the kept class as aliases, and its embedding text names them so
  the search still finds it. A kept class that now covers several
  countries gets a general name (``RENAMES``: ``dala_dala`` -> ``minibus``).
  Each class gets ``box_class``: the box class it exports as, or null for
  a ground area or line marking that the surface masks label instead.
* ``aliases``: removed duplicate or renamed name -> kept name.

An exported box keeps its fine class as the ``fine_type`` attribute, so a
speed-limit sign stays a speed-limit sign and a red light stays red; the
COCO category is the box class.

usage: python tools/make_ontology_v3.py [--check]
(--check only verifies that the written file is up to date)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONTOLOGY_DIR = ROOT / "annotation_pipeline" / "models" / "ontology"
V2 = ONTOLOGY_DIR / "traffic_ontology_v2.json"
V3 = ONTOLOGY_DIR / "traffic_ontology_v3.json"

# Exact duplicates: removed name -> kept name (same object, same sign).
ALIASES = {
    "guard_rail": "guardrail",
    "kangaroo_on_road_aus": "kangaroo_on_road",
    "priority_road_sign_de": "priority_road_sign",
    "cycle_track_red": "radweg_cycle_track",
    "bakkie": "pickup_truck",
    "left_curve_warning_sign": "curve_left_sign",
    "right_curve_warning_sign": "curve_right_sign",
    "level_crossing_warning_sign": "railway_crossing_sign",
    "ferry_connection_sign": "ferry_crossing_sign",
    "quayside_sign": "quayside_warning_sign",
    "y_junction_warning_sign": "y_junction_sign",
    "wildlife_warning_sign": "animal_crossing_sign",
    # Same sign, only the language of its text differs.
    "stop_sign_cn": "stop_sign",
    "stop_sign_kh": "stop_sign",
    "stop_sign_pr": "stop_sign",
    "stop_sign_cu": "stop_sign",
    "stop_sign_ca_m": "stop_sign",
    "yield_sign_us": "yield_sign",
    "yield_sign_cn": "yield_sign",
    "yield_sign_ca_m": "yield_sign",
    "no_entry_sign_kr": "no_entry_sign",
    "no_stopping_no_parking_sign_kr": "no_stopping_sign",
    "clearway_sign": "no_stopping_sign",
    "tope_warning_sign_mx": "speed_bump_sign",
    "bus_only_lane_sign_kr": "bus_lane_sign_uk",
    # Same symbol under two names.
    "minor_side_road_left_sign": "side_road_left_sign",
    "minor_side_road_right_sign": "side_road_right_sign",
    "crossroad_minor_road_sign": "crossroads_sign",
    # Same device or gantry under two names (one a brand or local name).
    "smarttag_lane_sign": "etc_lane_sign",
    "salik_gantry": "etc_gantry",
    "traffic_light_bus": "bus_signal",
    "traffic_light_tram": "tram_signal",
    "traffic_light_railway_crossing": "railway_signal",
    "traffic_light_vehicle_countdown": "countdown_signal",
    "traffic_light_warning_beacon": "flashing_beacon",
    "traffic_light_protected_turn": "arrow_turn_signal",
    # Same vehicle under a local name.
    "tuk_tuk": "auto_rickshaw",
    "xich_lo": "becak",
    "matatu": "dala_dala",
    "danfo": "dala_dala",
    "minibus_taxi_sa": "dala_dala",
    "pesero": "dala_dala",
    "angkot": "dala_dala",
    "car_rapide": "dala_dala",
    "boda_boda": "motorcycle",
    "habal_habal": "motorcycle",
    "karwa_taxi": "taxi",
}

# Kept classes that now stand for several countries get a general name.
# The old name becomes an alias too.
RENAMES = {
    "dala_dala": {
        "class_name": "minibus",
        "country": "Global",
        "description": "Minibus or minivan used as a shared taxi or route bus (matatu, danfo, dala dala, "
                       "angkot, pesero, car rapide, South African minibus taxi).",
        "grounding_prompt": "minibus",
        "embedding_text": "The minibus is a vehicle found worldwide: a minibus or minivan used as a shared "
                          "taxi or route bus, often brightly painted or crowded. Local names: matatu (Kenya), "
                          "danfo (Nigeria), dala dala (Tanzania), minibus taxi (South Africa), angkot "
                          "(Indonesia), pesero (Mexico), car rapide (Senegal). Typically found at urban "
                          "street, road, highway. Often appears near car, bus, motorcycle.",
    },
    "bus_lane_sign_uk": {
        "class_name": "bus_lane_sign",
        "country": "Global",
        "description": "Blue sign with a bus symbol or BUS text marking a bus-only lane.",
        "grounding_prompt": "blue bus lane sign",
        "embedding_text": "The bus lane sign is a traffic sign found worldwide: a blue rectangular sign "
                          "with a white bus symbol or BUS text, often with a downward arrow over the lane, "
                          "marking a bus-only lane (UK bus lane sign, Korean 전용 bus-only lane sign). "
                          "Mounted on post or overhead gantry.",
    },
}

# Ground areas, line and area markings, and road structures. The surface
# masks label these (surface_segmenter drops their boxes), so they export
# no box.
SURFACE = [
    "urban_road", "highway", "unpaved_road", "sidewalk", "curb",
    "traffic_island", "pedestrian_refuge_island", "brt_lane",
    "radweg_cycle_track", "rumble_strip_physical", "bridge", "tunnel",
    "lane_divider_broken", "lane_divider_solid", "no_passing_marking",
    "chevron_marking", "hatched_marking", "diagonal_stripes",
    "parking_bay_marking", "no_parking_zone_marking", "rumble_strip_marking",
    "snow_covered_road_marking", "tope", "speed_breaker_india",
]

# Box classes in export order: (name, supercategory, description, fine types).
BOX_CLASSES = [
    # --- people -------------------------------------------------------
    ("pedestrian", "person", "Person on foot, including children, elderly people, "
     "wheelchair users and street vendors.",
     ["pedestrian", "child_pedestrian", "elderly_pedestrian", "wheelchair_user",
      "street_vendor", "animal_herder"]),
    ("traffic_worker", "person", "Person working on the road: police directing traffic, "
     "flaggers, maintenance workers.",
     ["traffic_police_officer", "road_maintenance_worker", "traffic_controller"]),
    ("cyclist", "person", "Person riding a bicycle.", ["cyclist"]),
    ("motorcyclist", "person", "Person riding a motorcycle or scooter, including delivery riders.",
     ["motorcyclist", "delivery_rider"]),
    # --- vehicles -----------------------------------------------------
    ("car", "vehicle", "Passenger car of any body type (sedan, SUV, kei car, jeep), including taxis.",
     ["car", "suv", "kei_car", "taxi", "london_black_cab", "karwa_taxi", "willys_jeep"]),
    ("van", "vehicle", "Van or minivan.", ["van"]),
    ("pickup_truck", "vehicle", "Pickup truck with an open cargo bed.", ["pickup_truck"]),
    ("minibus", "vehicle", "Minibus or shared taxi; the local name is the fine type.",
     ["songthaew", "jeepney", "matatu", "angkot", "danfo", "minibus_taxi_sa", "car_rapide",
      "dala_dala", "pesero"]),
    ("bus", "vehicle", "Full-size bus: city, school, double-decker, BRT and decorated buses.",
     ["city_bus", "school_bus", "double_decker_bus", "transmilenio_bus", "diablo_rojo", "chiva_bus"]),
    ("truck", "vehicle", "Truck or heavy goods vehicle of any body.",
     ["truck", "semi_trailer", "tanker_truck", "concrete_mixer", "tow_truck", "jingle_truck",
      "road_train", "mining_truck", "snowplow"]),
    ("emergency_vehicle", "vehicle", "Ambulance, fire truck or police vehicle.",
     ["ambulance", "fire_truck", "police_vehicle"]),
    ("motorcycle", "vehicle", "Motorcycle or scooter, including motorcycle taxis and sidecar tricycles.",
     ["motorcycle", "scooter", "boda_boda", "habal_habal", "tricycle_ph"]),
    ("bicycle", "vehicle", "Bicycle, including cargo bikes.", ["bicycle", "bakfiets_cargo_bike"]),
    ("three_wheeler", "vehicle", "Motorised three-wheeler (auto rickshaw, tuk-tuk, tempo).",
     ["auto_rickshaw", "tuk_tuk", "qingqi_rickshaw", "electric_tempo", "nosimon"]),
    ("pedal_rickshaw", "vehicle", "Pedal-powered rickshaw or trishaw.",
     ["cycle_rickshaw", "becak", "xich_lo"]),
    ("tram", "vehicle", "Tram or streetcar.", ["tram"]),
    ("cart", "vehicle", "Animal-drawn or hand-pushed cart.",
     ["handcart", "bullock_cart", "tonga", "donkey_cart"]),
    # --- signs --------------------------------------------------------
    ("stop_sign", "traffic_sign", "Stop sign in any language or shape, including a school-bus stop arm.",
     ["stop_sign", "stop_sign_jp", "stop_sign_ca_m", "stop_sign_pr", "stop_sign_cu", "stop_sign_kh",
      "stop_sign_cn", "school_bus_stop_arm"]),
    ("yield_sign", "traffic_sign", "Yield / give-way sign.",
     ["yield_sign", "yield_sign_us", "yield_sign_ca_m", "yield_sign_cn"]),
    ("speed_limit_sign", "traffic_sign", "Speed limit sign and its end or national-limit forms.",
     ["speed_limit_sign", "end_speed_limit_sign", "national_speed_limit_sign",
      "end_national_speed_limit_sign"]),
    ("prohibitory_sign", "traffic_sign", "Regulatory sign that forbids or restricts (red ring or bar).",
     ["no_entry_sign", "no_entry_sign_kr", "no_parking_sign", "no_stopping_sign", "no_overtaking_sign",
      "no_u_turn_sign", "no_left_turn_sign", "no_right_turn_sign", "weight_limit_sign",
      "height_limit_sign", "width_limit_sign", "clearway_sign", "red_route_sign",
      "restricted_vehicle_access_sign", "minimum_distance_sign", "no_horn_sign",
      "no_animal_drawn_vehicles_sign", "no_truck_overtaking_sign", "no_pedestrians_sign",
      "no_bicycles_sign", "no_motorcycles_sign", "no_motor_vehicles_sign", "no_buses_sign",
      "no_large_goods_vehicles_sign", "no_trailer_vehicles_sign", "no_dangerous_goods_vehicles_sign",
      "no_explosive_goods_vehicles_sign", "no_water_pollutant_vehicles_sign",
      "road_closed_to_all_sign_jp", "road_closed_sign_kr", "no_stopping_no_parking_sign_kr",
      "logging_truck_warning_sign", "seasonal_road_closure_sign"]),
    ("mandatory_sign", "traffic_sign", "Regulatory sign that commands (blue disc: direction, lane, keep left).",
     ["keep_left_sign", "keep_right_sign", "keep_left_sign_aus", "pass_either_side_sign",
      "straight_only_sign", "left_only_sign", "right_only_sign", "roundabout_sign",
      "mini_roundabout_sign", "left_or_right_turn_only_sign", "straight_or_right_only_sign",
      "straight_or_left_only_sign", "snow_chains_compulsory_sign", "pedestrian_lane_sign",
      "end_pedestrian_lane_sign", "cycle_lane_sign", "end_cycle_lane_sign", "bus_lane_sign_uk",
      "tram_only_sign_kr", "bus_only_lane_sign_kr", "hov_lane_sign", "hov_lane_sign_kr",
      "ebike_lane_sign", "slow_sign_jp", "uturn_permitted_sign"]),
    ("priority_sign", "traffic_sign", "Priority-road and priority-over-oncoming signs.",
     ["priority_road_sign", "end_priority_road_sign", "give_priority_to_oncoming_sign",
      "priority_over_oncoming_sign", "one_lane_bridge_sign_nz"]),
    ("warning_sign", "traffic_sign", "Warning sign (red-bordered triangle or yellow diamond).",
     ["pedestrian_crossing_sign", "children_crossing_sign", "school_zone_sign", "bicycle_crossing_sign",
      "railway_crossing_sign", "traffic_signal_ahead_sign", "roundabout_ahead_sign", "roadworks_sign",
      "construction_ahead_sign", "merge_traffic_sign", "two_way_traffic_sign", "crossroads_sign",
      "t_junction_sign", "y_junction_sign", "curve_left_sign", "curve_right_sign", "double_curve_sign",
      "hairpin_bend_sign", "narrow_road_sign", "slippery_road_sign", "speed_bump_sign",
      "uneven_road_sign", "animal_crossing_sign", "deer_crossing_sign", "falling_rocks_sign",
      "crosswind_sign", "flood_warning_sign", "school_patrol_sign", "reindeer_crossing_sign",
      "avalanche_warning_sign", "tunnel_ahead_sign", "camel_warning_sign", "sand_drift_warning_sign",
      "kangaroo_warning_sign", "road_train_warning_sign", "floodway_sign_aus", "tapir_crossing_sign",
      "winter_hazard_sign", "steep_descent_sign", "general_danger_sign", "icy_slippery_road_sign",
      "right_hairpin_bend_sign", "left_hairpin_bend_sign", "right_reverse_bend_sign",
      "left_reverse_bend_sign", "series_of_bends_sign", "loop_warning_sign", "side_road_right_sign",
      "side_road_left_sign", "y_intersection_left_sign", "y_intersection_right_sign",
      "major_t_junction_sign", "crossroad_minor_road_sign", "minor_side_road_right_sign",
      "minor_side_road_left_sign", "merge_from_right_sign", "merge_from_left_sign", "steep_ascent_sign",
      "ferry_warning_sign", "quayside_warning_sign", "opening_bridge_warning_sign",
      "low_flying_aircraft_sign", "divided_highway_begins_sign", "divided_highway_ends_sign",
      "school_bus_stop_ahead_sign", "low_bridge_sign_uk", "hump_bridge_sign", "soft_verge_sign",
      "priority_intersection_sign", "personal_transporter_sign_cz", "volcano_hazard_sign",
      "monkey_crossing_sign", "unsealed_road_sign_aus", "livestock_crossing_sign_aus",
      "sandstorm_warning_sign_sa", "wadi_flood_warning_sign_sa", "tope_warning_sign_mx",
      "high_speed_rail_sign", "snowmobile_crossing_sign", "thin_ice_sign"]),
    ("information_sign", "traffic_sign", "Information, service or zone sign (parking, one-way, bus stop, "
     "camera, toll lane, zones).",
     ["one_way_sign", "parking_sign", "bus_stop_sign", "hospital_sign", "fuel_station_sign",
      "emergency_phone_sign", "pedestrian_zone_sign", "environmental_zone_sign",
      "environmental_zone_end_sign", "traffic_calming_zone_sign", "end_traffic_calming_zone_sign",
      "bicycle_street_sign", "bicycle_priority_crossing_sign", "controlled_parking_zone_sign",
      "all_way_plaque", "school_zone_sign_kr", "disabled_protection_zone_sign_kr",
      "senior_protection_zone_sign", "cctv_enforcement_sign", "speed_camera_sign",
      "speed_camera_warning_sign_sa", "speed_camera_sign_cn", "bicycle_parking_sign_kr",
      "jeepney_stop_sign", "evacuation_route_sign", "tsunami_evacuation_sign_jp", "etc_lane_sign",
      "smarttag_lane_sign", "expressway_toll_sign", "truck_route_sign", "bushfire_warning_sign_aus",
      "brt_sign", "diversion_detour_sign_kr", "ferry_crossing_sign"]),
    ("direction_sign", "traffic_sign", "Direction, guide or route sign and route marker shields.",
     ["guide_information_sign", "motorway_sign", "interstate_shield", "state_route_shield",
      "us_route_marker", "county_route_marker", "bicycle_route_marker", "bicycle_route_sign",
      "ncn_route_marker", "national_route_sign_aus", "state_route_sign_aus", "primary_route_sign_uk",
      "public_footpath_sign", "bridleway_sign", "bilingual_road_sign_nb", "arabic_road_sign",
      "mosque_direction_sign", "tourist_sign_cn"]),
    ("variable_message_sign", "traffic_sign", "Electronic variable message sign.", ["variable_message_sign"]),
    ("temporary_sign", "traffic_sign", "Temporary or roadworks sign, road-closed and detour signs, arrow boards.",
     ["temporary_traffic_sign", "road_closed_sign", "detour_sign", "arrow_board"]),
    ("unreadable_traffic_sign", "traffic_sign", "Traffic sign whose type cannot be read.",
     ["unreadable_traffic_sign"]),
    # --- signals (the light state is in the fine type) ----------------
    ("traffic_light", "traffic_signal", "Vehicle traffic light; red, yellow, green, off and arrows are fine types.",
     ["traffic_light_3_phase", "traffic_light_2_phase", "traffic_light_red", "traffic_light_yellow",
      "traffic_light_green", "traffic_light_off", "traffic_light_arrow_left", "traffic_light_arrow_right",
      "traffic_light_arrow_straight", "traffic_light_protected_turn", "traffic_light_permitted_turn",
      "arrow_turn_signal", "temporary_traffic_signal", "traffic_light_ramp_metering",
      "traffic_light_variable_motorway", "traffic_light_emergency_preemption"]),
    ("pedestrian_signal", "traffic_signal", "Pedestrian (and toucan or equestrian) signal head.",
     ["pedestrian_signal", "traffic_light_pedestrian_red", "traffic_light_pedestrian_green",
      "traffic_light_pedestrian_countdown", "traffic_light_toucan_red", "traffic_light_toucan_green",
      "traffic_light_equestrian", "traffic_light_pedestrian_hybrid_beacon", "ampelmann_signal"]),
    ("bicycle_signal", "traffic_signal", "Bicycle signal head.",
     ["bicycle_signal", "traffic_light_bicycle_red", "traffic_light_bicycle_yellow",
      "traffic_light_bicycle_green"]),
    ("public_transport_signal", "traffic_signal", "Tram or bus signal.",
     ["tram_signal", "bus_signal", "traffic_light_tram", "traffic_light_bus"]),
    ("railway_signal", "traffic_signal", "Railway or level-crossing signal.",
     ["railway_signal", "traffic_light_railway_crossing"]),
    ("warning_beacon", "traffic_signal", "Flashing beacon, including school beacons and Belisha beacons.",
     ["flashing_beacon", "traffic_light_warning_beacon", "traffic_light_school_beacon", "belisha_beacon"]),
    ("countdown_display", "traffic_signal", "Vehicle countdown timer next to a signal.",
     ["countdown_signal", "traffic_light_vehicle_countdown"]),
    # --- markings -----------------------------------------------------
    ("crosswalk", "road_marking", "Painted pedestrian crossing (zebra, ladder, controlled, school).",
     ["zebra_crossing", "pedestrian_crossing_controlled", "school_crossing_marking", "ladder_crossing"]),
    ("stop_line", "road_marking", "Stop line.", ["stop_line"]),
    ("give_way_line", "road_marking", "Give-way line or shark teeth.", ["give_way_line", "shark_tooth_marking"]),
    ("arrow_marking", "road_marking", "Painted lane arrow; the direction is the fine type.",
     ["turn_arrow", "straight_arrow", "left_turn_arrow", "right_turn_arrow", "straight_left_arrow",
      "straight_right_arrow", "left_right_arrow", "u_turn_arrow"]),
    ("symbol_marking", "road_marking", "Painted symbol or lane word: bus, bicycle, HOV, diamond, speed hump, "
     "cycle box.",
     ["bus_lane_marking", "bicycle_lane_marking", "hov_lane_marking", "diamond_warning_marking",
      "speed_hump_marking", "cycle_box_marking"]),
    ("raised_pavement_marker", "road_marking", "Raised pavement marker (cat's eye).", ["raised_pavement_marker"]),
    # --- infrastructure -----------------------------------------------
    ("streetlight", "infrastructure", "Street lamp (the lamp head and its pole).", ["streetlight"]),
    ("bollard", "infrastructure", "Rigid bollard.", ["bollard"]),
    ("delineator_post", "infrastructure", "Delineator, flexible post or snow pole.",
     ["delineator_post", "flexible_post", "snow_pole_marker"]),
    ("guardrail", "infrastructure", "Guardrail or crash barrier.", ["guardrail"]),
    ("road_median", "infrastructure", "Raised road median.", ["road_median"]),
    ("crash_cushion", "infrastructure", "Crash cushion or impact attenuator.", ["crash_cushion"]),
    ("bus_stop", "infrastructure", "Bus stop pole or shelter.", ["bus_stop", "bus_shelter"]),
    ("toll_facility", "infrastructure", "Toll booth or toll gantry.", ["toll_booth", "etc_gantry", "salik_gantry"]),
    ("road_mirror", "infrastructure", "Convex road mirror.", ["convex_road_mirror"]),
    ("emergency_phone", "infrastructure", "Roadside emergency phone.", ["emergency_phone"]),
    ("parking_meter", "infrastructure", "Parking meter or pay station.", ["parking_meter", "parking_pay_station"]),
    ("manhole_cover", "infrastructure", "Manhole cover.", ["manhole_cover"]),
    ("traffic_camera", "infrastructure", "Traffic or enforcement camera.", ["traffic_camera"]),
    ("billboard", "infrastructure", "Billboard or advertising board.", ["billboard"]),
    ("shop_sign", "infrastructure", "Shop or business sign.", ["shop_sign"]),
    # --- temporary ----------------------------------------------------
    ("traffic_cone", "temporary", "Traffic cone.", ["traffic_cone"]),
    ("temporary_barrier", "temporary", "Barricade, construction or water-filled barrier, checkpoint.",
     ["barricade", "construction_barrier", "water_filled_barrier", "military_checkpoint_mx"]),
    # --- animals ------------------------------------------------------
    ("animal", "animal", "Animal on or near the road; the species is the fine type.",
     ["kangaroo_on_road", "camel_on_road", "cow_on_road", "elephant_on_road", "sheep_on_road",
      "wildlife_on_road"]),
]


def _merge_lists(a: list, b: list) -> list:
    return list(dict.fromkeys([*a, *b]))


def build(v2: dict) -> dict:
    classes = v2["classes"]
    names = [c["class_name"] for c in classes]
    if len(set(names)) != len(names):
        raise SystemExit("v2 has repeated class names")
    by_name = {c["class_name"]: c for c in classes}

    box_of: dict[str, str | None] = {n: None for n in SURFACE}
    listed_alias: dict[str, str] = {}
    for box, _sup, _desc, fines in BOX_CLASSES:
        for fine in fines:
            if fine in ALIASES:
                listed_alias[fine] = box  # may stay listed; checked below
                continue
            if fine in box_of:
                raise SystemExit(f"{fine} is assigned twice")
            box_of[fine] = box
    for alias, kept in ALIASES.items():
        if kept not in box_of:
            raise SystemExit(f"{alias} -> {kept}, but {kept} has no box class")
        if alias in listed_alias and listed_alias[alias] != box_of[kept]:
            raise SystemExit(f"{alias} is listed under {listed_alias[alias]}, its kept {kept} under {box_of[kept]}")
    unknown = (set(box_of) | set(ALIASES) | set(ALIASES.values())) - set(names)
    if unknown:
        raise SystemExit(f"names not in v2: {sorted(unknown)}")
    missing = set(names) - set(box_of) - set(ALIASES)
    if missing:
        raise SystemExit(f"v2 classes without a place in v3: {sorted(missing)}")

    for old in RENAMES:
        if old not in box_of:
            raise SystemExit(f"renamed {old} has no box class")
    final = {n: RENAMES.get(n, {}).get("class_name", n) for n in names}
    out_aliases = {a: final[k] for a, k in ALIASES.items()}
    out_aliases.update({old: r["class_name"] for old, r in RENAMES.items()})

    out_classes = []
    for c in classes:
        name = c["class_name"]
        if name in ALIASES:
            continue
        entry = copy.deepcopy(c)
        merged = [a for a, k in ALIASES.items() if k == name]
        if name in RENAMES:
            entry.update(RENAMES[name])
            merged = [name, *merged]
        if merged:
            sem = entry.setdefault("semantic_information", {})
            for alias in merged:
                other = by_name[alias].get("semantic_information", {})
                for key in ("keywords", "synonyms", "aliases"):
                    sem[key] = _merge_lists(sem.get(key) or [], other.get(key) or [])
                sem["aliases"] = _merge_lists(sem["aliases"], [alias])
            entry["merged_v2_classes"] = merged
            if name not in RENAMES:
                # The search embeds this text: let it find the merged names too.
                extra = _merge_lists(
                    [a.replace("_", " ") for a in merged],
                    [k for a in merged for k in by_name[a].get("semantic_information", {}).get("keywords") or []],
                )
                text = entry.get("embedding_text", "").rstrip()
                entry["embedding_text"] = f"{text} Also covers: {', '.join(extra)}."
        entry["box_class"] = box_of[name]
        out_classes.append(entry)

    box_classes = []
    for idx, (box, sup, desc, fines) in enumerate(BOX_CLASSES, start=1):
        box_classes.append({
            "id": idx,
            "name": box,
            "supercategory": sup,
            "description": desc,
            "fine_types": [final[f] for f in fines if f not in ALIASES],
            "merged_v2_classes": [a for a in out_aliases if (ALIASES.get(a, a)) in fines],
        })

    return {
        "ontology_name": v2.get("ontology_name", "traffic_ontology"),
        "version": "3.0",
        "derived_from": f"traffic_ontology_v2.json (version {v2.get('version')})",
        "countries": v2.get("countries", []),
        "categories": v2.get("categories", []),
        "notes": [
            "Box classes are the exported COCO categories (fixed ids 1..N); the fine class of a box "
            "is kept as its 'fine_type' attribute.",
            "Classes with box_class null are ground areas, line markings or road structures; the "
            "surface masks label them and they export no box.",
            "aliases maps removed duplicate and renamed v2 names to the kept name.",
            "Generated by tools/make_ontology_v3.py; edit the mapping there, not this file.",
        ],
        "box_classes": box_classes,
        "surface_types": SURFACE,
        "aliases": out_aliases,
        "classes": out_classes,
    }


def render(v3: dict) -> str:
    return json.dumps(v3, indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="fail if the written v3 file is out of date")
    args = parser.parse_args()
    text = render(build(json.loads(V2.read_text(encoding="utf-8"))))
    if args.check:
        if not V3.exists() or V3.read_text(encoding="utf-8") != text:
            sys.exit(f"{V3.name} is out of date; run python tools/make_ontology_v3.py")
        print(f"{V3.name} is up to date")
        return
    V3.write_text(text, encoding="utf-8")
    v3 = json.loads(text)
    n_surface = sum(1 for c in v3["classes"] if c["box_class"] is None)
    print(f"wrote {V3.relative_to(ROOT)}: {len(v3['box_classes'])} box classes, "
          f"{len(v3['classes'])} fine classes ({n_surface} surface-only), "
          f"{len(ALIASES)} duplicates merged, {len(RENAMES)} renamed")


if __name__ == "__main__":
    main()
