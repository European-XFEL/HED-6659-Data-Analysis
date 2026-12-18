"""HED input paths used when Karabo builds the Metro context."""

VISAR_DEVICES = {
    "KEPLER1": {
        "arm": "COMP_HED_VISAR/MDL/VISAR_SENSITIVITY_ARM_1",
        "trigger": "HED_EXP_VISAR/TSYS/ARM_1_TRIG",
        "detector": ("HED_SYDOR_TEST/CAM/KEPLER_1:daqOutput", "data.image.pixels"),
        "ctrl": "HED_SYDOR_TEST/CTRL/CONTROL_UNIT_1",
    },
    "KEPLER2": {
        "arm": "COMP_HED_VISAR/MDL/VISAR_SENSITIVITY_ARM_2",
        "trigger": "HED_EXP_VISAR/TSYS/ARM_2_TRIG",
        "detector": ("HED_SYDOR_TEST/CAM/KEPLER_2:daqOutput", "data.image.pixels"),
        "ctrl": "HED_SYDOR_TEST/CTRL/CONTROL_UNIT_2",
    },
    "VISAR_1w": {
        "arm": "COMP_HED_VISAR/MDL/VISAR_SENSITIVITY_ARM_3",
        "trigger": "HED_EXP_VISAR/TSYS/ARM_3_TRIG",
        "detector": ("HED_EXP_VISAR/EXP/ARM_3_STREAK:daqOutput", "data.image.pixels"),
        "ctrl": "HED_EXP_VISAR/EXP/ARM_3_STREAK",
    },
    "VISAR_2w": {
        "arm": "COMP_HED_VISAR/MDL/VISAR_SENSITIVITY_ARM_2",
        "trigger": "HED_EXP_VISAR/TSYS/ARM_2_TRIG",
        "detector": ("HED_IA2_LH/EXP/HAM_STREAK_CAMERA:daqOutput", "data.image.pixels"),
        "ctrl": "HED_IA2_LH/EXP/HAM_STREAK_CAMERA",
    },
    "SOP": {
        "trigger": "HED_EXP_VISAR/TSYS/SOP_TRIG",
        "detector": ("HED_EXP_VISAR/EXP/SOP_STREAK:daqOutput", "data.image.pixels"),
        "ctrl": "HED_EXP_VISAR/EXP/SOP_STREAK",
    },
}

VAREX_SOURCES = {
    "VAREX1": "HED_EXP_VAREX/CAM/1:daqOutput",
    "VAREX2": "HED_EXP_VAREX/CAM/2:daqOutput",
}
