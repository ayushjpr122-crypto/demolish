import os
import sqlite3
import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.getenv("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.expanduser(os.getenv("DB_PATH", os.path.join(BASE_DIR, "database", "freight_forecasting.db")))

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()

# Expand East Coast Indian Ports & Loading Origin Ports in Ports Table
all_ports = [
    # Indian East Coast Ports
    (1, "Paradip", "India", 300.0, 48.0, 16.0, 17.5, 180000, 3500.0, 65000.0, "Mechanized CHP, grab unloaders", "Tidal range 1.0m-2.8m", "Night nav up to 260m", "Compulsory", "Cyclone prone Oct-Dec", 42.0, 56.0),
    (2, "Visakhapatnam", "India", 320.0, 50.0, 18.1, 20.0, 200000, 4200.0, 70000.0, "Outer harbour conveyor, grab unloaders", "Tidal range 0.5m-2.2m", "24/7 navigation", "Compulsory", "Outer harbour open to swell", 38.0, 48.0),
    (3, "Gangavaram", "India", 305.0, 50.0, 18.5, 21.0, 200000, 2200.0, 80000.0, "High-capacity continuous unloaders", "All-weather, tidal 1.5m", "24/7 operations", "Private pilotage", "Deep breakwater protected", 32.0, 40.0),
    (4, "Gopalpur", "India", 230.0, 32.2, 12.5, 14.0, 75000, 1200.0, 35000.0, "Mobile harbor cranes, reclaimer", "Tidal 1.2m", "Daylight pilotage", "Compulsory", "Monsoon swells Jun-Sep", 48.0, 60.0),
    (5, "Dhamra", "India", 300.0, 48.0, 17.5, 19.0, 180000, 1800.0, 75000.0, "High-speed stockyard reclaimer", "Tidal assistance for draft 18m", "Night nav permitted", "Compulsory", "Monsoon squalls", 36.0, 44.0),
    (6, "Sagar - Sandheads", "India", 330.0, 55.0, 20.0, 22.0, 250000, 0.0, 45000.0, "Deep-water transshipment / floating cranes", "Open sea anchorage", "Daylight transshipment", "Pilotage required", "Monsoon sea state", 40.0, 48.0),
    (7, "Haldia", "India", 230.0, 32.2, 8.5, 9.5, 55000, 2500.0, 30000.0, "Lock gate entrance, mobile cranes", "Strict river bar draft restrictions", "Daylight river pilotage", "Long river pilotage 80NM", "Fog winter, bore tides", 60.0, 72.0),
    
    # Global Origin Loading Ports
    (8, "Gladstone", "Australia", 315.0, 50.0, 17.2, 19.5, 180000, 2800.0, 95000.0, "RGT & RG Tanna coal terminals", "Tidal range up to 3.5m", "24/7 navigation", "Compulsory", "Tropical cyclone season Dec-Apr", 28.0, 32.0),
    (9, "Newcastle", "Australia", 300.0, 47.0, 15.2, 16.8, 170000, 2400.0, 90000.0, "NCIG & PWCS coal loading berths", "Tidal 1.5m", "24/7 navigation", "Compulsory", "East Coast Low storms", 30.0, 34.0),
    (10, "Baltimore", "USA", 290.0, 45.0, 14.5, 15.5, 120000, 1500.0, 60000.0, "CSX & CNX coal terminals", "Chesapeake channel draft", "24/7 navigation", "Compulsory", "Winter ice protocols", 36.0, 42.0),
    (11, "Maputo / Beira", "Mozambique", 260.0, 40.0, 12.8, 14.0, 85000, 1100.0, 40000.0, "Matola coal terminal", "Channel dredging dependent", "Daylight pilotage", "Compulsory", "Indian Ocean cyclones Jan-Mar", 45.0, 52.0),
    (12, "Taman", "Russia", 275.0, 43.0, 14.0, 15.0, 110000, 1400.0, 50000.0, "OTKO coal export terminal", "Black sea swell", "24/7 navigation", "Compulsory", "Winter gale winds", 38.0, 45.0),
    (13, "Tanjung Bara", "Indonesia", 250.0, 38.0, 13.0, 14.5, 80000, 1000.0, 70000.0, "Kaltim Prima Coal terminal", "Tidal range 2.0m", "24/7 operations", "Private pilotage", "Tropical rain squalls", 25.0, 30.0)
]

cursor.execute("DELETE FROM ports;")
cursor.executemany("""
    INSERT INTO ports VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
""", all_ports)

conn.commit()
conn.close()
print("✓ Updated ports database table with 13 origin/destination ports for East Coast India trade.")
