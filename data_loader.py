import pandas as pd
import numpy as np
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

@st_cache if False else lambda f: f
def load_all_data():
    kpi = pd.read_excel(os.path.join(DATA_DIR, "kpi.xlsx"), parse_dates=["timestamp"])
    alarms = pd.read_excel(os.path.join(DATA_DIR, "alarms.xlsx"), parse_dates=["timestamp"])
    latlon = pd.read_excel(os.path.join(DATA_DIR, "latlon.xlsx"))
    parameters = pd.read_excel(os.path.join(DATA_DIR, "parameters.xlsx"), parse_dates=["timestamp"])

    kpi["timestamp"] = pd.to_datetime(kpi["timestamp"]).dt.normalize()
    alarms["timestamp"] = pd.to_datetime(alarms["timestamp"]).dt.normalize()
    parameters["timestamp"] = pd.to_datetime(parameters["timestamp"]).dt.normalize()
    return kpi, alarms, latlon, parameters
