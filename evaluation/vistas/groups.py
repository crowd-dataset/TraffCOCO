"""Coarse evaluation groups shared by Mapillary Vistas v2 labels and the TraffCOCO ontology."""

import re

# Vistas v2 instance label name (regex) -> group. 'ignore' regions neither count as misses nor as false boxes.
VISTAS = [
    (
        r"human--person--person-group|object--vehicle--vehicle-group|object--traffic-sign--.*back"
        r"|traffic-sign--ambiguous|object--sign--(back|information|other|ambiguous)",
        "ignore",
    ),
    (r"human--person--individual", "person"),
    (r"human--rider--(bicyclist|motorcyclist|other-rider)", "rider"),
    (r"object--vehicle--car$", "car"),
    (r"object--vehicle--(caravan|trailer)", "truck"),
    (r"object--vehicle--truck", "truck"),
    (r"object--vehicle--bus", "bus"),
    (r"object--vehicle--motorcycle", "motorcycle"),
    (r"object--vehicle--bicycle", "bicycle"),
    (r"object--vehicle--on-rails", "tram"),
    (r"object--vehicle--(other-vehicle|wheeled-slow)", "other_vehicle"),
    (r"object--traffic-light--(general|other)", "traffic_light"),
    (r"object--traffic-light--(pedestrians|cyclists)", "ped_bike_signal"),
    (r"object--traffic-sign--(front|direction-front|information-parking|temporary-front)", "traffic_sign"),
    (r"object--street-light", "streetlight"),
    (r"object--(billboard|sign--advertisement|sign--store|banner)", "commercial_sign"),
    (r"object--traffic-cone", "traffic_cone"),
    (r"marking--discrete--crosswalk-zebra|construction--flat--crosswalk-plain", "crosswalk"),
    (r"marking--discrete--give-way", "give_way"),
    (r"construction--barrier--temporary", "temp_barrier"),
    (r"object--parking-meter", "parking_meter"),
    (r"marking--discrete--arrow", "arrow"),
    (r"marking--discrete--stop-line", "stop_line"),
    (r"object--manhole", "manhole"),
    (r"animal--ground-animal", "animal"),
    (r"object--cctv-camera", "camera"),
]


def vistas_group(name):
    for pat, g in VISTAS:
        if re.search(pat, name):
            return g
    return None


CAR = {
    "car",
    "suv",
    "van",
    "taxi",
    "kei_car",
    "london_black_cab",
    "police_vehicle",
    "willys_jeep",
    "bakkie",
    "karwa_taxi",
    "pesero",
}
TRUCK = {
    "truck",
    "semi_trailer",
    "tanker_truck",
    "concrete_mixer",
    "tow_truck",
    "fire_truck",
    "jingle_truck",
    "road_train",
    "mining_truck",
    "snowplow",
}
BUS = {
    "city_bus",
    "school_bus",
    "double_decker_bus",
    "transmilenio_bus",
    "chiva_bus",
    "diablo_rojo",
    "car_rapide",
    "matatu",
    "danfo",
    "dala_dala",
    "jeepney",
    "minibus_taxi_sa",
    "songthaew",
    "angkot",
}
TWO_WHEEL = {"motorcycle", "scooter", "boda_boda", "habal_habal"}
OTHER_VEH = {
    "auto_rickshaw",
    "tuk_tuk",
    "cycle_rickshaw",
    "becak",
    "xich_lo",
    "handcart",
    "bullock_cart",
    "nosimon",
    "electric_tempo",
    "qingqi_rickshaw",
    "tonga",
    "tricycle_ph",
    "donkey_cart",
}
PERSON = {
    "pedestrian",
    "child_pedestrian",
    "elderly_pedestrian",
    "traffic_police_officer",
    "wheelchair_user",
    "road_maintenance_worker",
    "street_vendor",
    "animal_herder",
    "traffic_controller",
}


def primary_group(groups):
    """The one group a box is scored in when its class allows several: car first, then
    other_vehicle (a rickshaw is not a bicycle), else the alphabetically first."""
    if "car" in groups:
        return "car"
    if "other_vehicle" in groups:
        return "other_vehicle"
    return sorted(groups)[0]


def pred_groups(cls, super_cat):
    """Groups a predicted class may match (a set: ambiguous classes accept more than one)."""
    if cls in CAR:
        return {"car"} | ({"truck"} if cls in {"van", "bakkie"} else set())
    if cls in {"pickup_truck", "ambulance"}:
        return {"car", "truck"}
    if cls in TRUCK:
        return {"truck"}
    if cls in BUS:
        return {"bus", "car"} if cls in {"songthaew", "angkot", "jeepney", "matatu"} else {"bus"}
    if cls in TWO_WHEEL:
        return {"motorcycle"}
    if cls in {"bicycle", "bakfiets_cargo_bike"}:
        return {"bicycle"}
    if cls.endswith("_on_road"):
        return {"animal"}
    if cls == "ampelmann_signal":
        return {"ped_bike_signal"}
    if cls in {"traffic_camera"}:
        return {"camera"}
    if cls in {"billboard", "shop_sign"}:
        return {"commercial_sign"}
    if cls.endswith("_sign") or cls.endswith("_sign_jp") or cls.endswith("_sign_de"):
        return {"traffic_sign"}
    if cls == "tram":
        return {"tram"}
    if cls in OTHER_VEH:
        return {"other_vehicle", "motorcycle", "bicycle"}
    if cls in PERSON:
        return {"person"}
    if cls in {"cyclist", "motorcyclist", "delivery_rider"}:
        return {"rider"}
    if cls in {"pedestrian_signal", "bicycle_signal"} or re.match(r"traffic_light_(pedestrian|bicycle|toucan)", cls):
        return {"ped_bike_signal"}
    if super_cat == "traffic_signal":
        return {"traffic_light"}
    if super_cat == "traffic_sign" or cls in {"temporary_traffic_sign", "road_closed_sign", "detour_sign"}:
        return {"traffic_sign"}
    if cls == "streetlight":
        return {"streetlight"}
    if cls in {"billboard", "shop_sign"}:
        return {"commercial_sign"}
    if cls == "traffic_cone":
        return {"traffic_cone"}
    if cls in {"zebra_crossing", "pedestrian_crossing_controlled", "school_crossing_marking", "ladder_crossing"}:
        return {"crosswalk"}
    if cls == "turn_arrow" or cls.endswith("_arrow"):
        return {"arrow"}
    if cls == "stop_line":
        return {"stop_line"}
    if cls in {"give_way_line", "shark_tooth_marking"}:
        return {"give_way"}
    if cls in {"barricade", "construction_barrier", "water_filled_barrier"}:
        return {"temp_barrier"}
    if cls in {"parking_meter", "parking_pay_station"}:
        return {"parking_meter"}
    if cls == "manhole_cover":
        return {"manhole"}
    return set()  # no Vistas counterpart: not scored
