-- Freight Rates Table
CREATE TABLE IF NOT EXISTS freight_rates (
    date TEXT,
    bdi REAL,
    bci REAL,    -- Baltic Capesize Index
    bpi REAL,    -- Baltic Panamax Index
    bsi REAL,    -- Baltic Supramax Index
    bhi REAL,    -- Baltic Handysize Index
    route TEXT,
    vessel_class TEXT,
    rate_usd_per_tonne REAL,
    rate_usd_per_day REAL,
    source TEXT,
    PRIMARY KEY (date, route, vessel_class)
);

-- Vessel Fleet Data
CREATE TABLE IF NOT EXISTS vessels (
    imo_number INTEGER PRIMARY KEY,
    vessel_name TEXT,
    vessel_class TEXT,
    dwt INTEGER,
    gt INTEGER,
    nt INTEGER,
    loa REAL,
    beam REAL,
    draft REAL,
    cargo_capacity INTEGER,
    speed REAL,
    fuel_consumption REAL,
    has_crane BOOLEAN,
    open_date TEXT,
    availability TEXT,
    last_position TEXT
);

-- Port Infrastructure
CREATE TABLE IF NOT EXISTS ports (
    port_id INTEGER PRIMARY KEY,
    port_name TEXT,
    country TEXT,
    max_loa REAL,
    max_beam REAL,
    max_draft REAL,
    channel_depth REAL,
    max_dwt INTEGER,
    berth_length REAL,
    cargo_handling_rate REAL,
    cargo_equipment TEXT,
    tidal_restrictions TEXT,
    daylight_restrictions TEXT,
    pilotage_restrictions TEXT,
    weather_restrictions TEXT,
    avg_loading_time REAL,
    avg_discharge_time REAL
);

-- AIS Data
CREATE TABLE IF NOT EXISTS ais_data (
    timestamp TEXT,
    imo_number INTEGER,
    vessel_name TEXT,
    latitude REAL,
    longitude REAL,
    speed REAL,
    status TEXT,
    port TEXT,
    anchorage_time REAL,
    berthing_time TEXT,
    departure_time TEXT,
    dwell_time REAL,
    queue_position INTEGER,
    FOREIGN KEY (imo_number) REFERENCES vessels(imo_number)
);

-- Cargo Demand
CREATE TABLE IF NOT EXISTS cargo_demand (
    date TEXT,
    country TEXT,
    commodity TEXT,
    import_quantity REAL,
    export_quantity REAL,
    price_usd_per_tonne REAL,
    port TEXT,
    PRIMARY KEY (date, country, commodity, port)
);

-- Economic Indicators
CREATE TABLE IF NOT EXISTS economic_indicators (
    date TEXT,
    indicator TEXT,
    value REAL,
    country TEXT,
    source TEXT,
    PRIMARY KEY (date, indicator, country)
);

-- Weather Data
CREATE TABLE IF NOT EXISTS weather_data (
    date TEXT,
    location TEXT,
    cyclone_name TEXT,
    wind_speed REAL,
    wave_height REAL,
    rainfall REAL,
    port_closure BOOLEAN,
    PRIMARY KEY (date, location)
);

-- Chartering Data
CREATE TABLE IF NOT EXISTS chartering (
    fixture_date TEXT,
    charter_type TEXT,
    vessel_class TEXT,
    cargo_quantity REAL,
    route TEXT,
    freight_rate REAL,
    contract_duration TEXT,
    num_voyages INTEGER,
    laycan TEXT,
    demurrage_rate REAL,
    bunker_clause TEXT,
    actual_cost REAL,
    PRIMARY KEY (fixture_date, vessel_class, route)
);