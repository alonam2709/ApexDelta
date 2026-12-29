import pandas as pd
"""
Module containing data for F1 2025 drivers with their attributes and statistics.
"""
class Driver:
    def __init__(self, name, team, number, nationality, age,
                 overall_rating, experience,racecraft, awareness, pace ):
        self.name = name
        self.team = team
        self.number = number
        self.nationality = nationality
        self.age = age
        self.overall_rating = overall_rating
        self.experience = experience
        self.racecraft = racecraft
        self.awareness = awareness
        self.pace = pace
        
    def __str__(self):
        return f"{self.name} ({self.team})"
# 2025 F1 Drivers with realistic attributes based on F125 Game
'''Experience (EXP): More races equals a higher score. Rookies can be expected to have a lower experience score as the number of F1 races and finishing positions have a bigger impact.
Racecraft (RAC): If this driver has shown their ability in working through the pack, they’ll have a higher Racecraft score. Considerations are given based on their ability to finish the race higher than where they started.
Awareness (AWA): Awareness rewards drivers who avoid the stewards' room. A more severe penalty will have a greater impact on how Awareness is adjusted.
Pace (PAC): The Pace stat reflects how close a driver is to matching the fastest Race and Qualifying lap times for each race weekend, and how that compares to their teammate.
Overall Rating (RTG): Combining these stats together, an Overall rating is given with Pace having the biggest impact. '''
DRIVERS_2025 = {
    "verstappen_2025": Driver("Max Verstappen", "Red Bull Racing", 1, "Dutch", 27, 93, 87, 93, 75, 96),
    "tsunoda_2025": Driver("Yuki Tsunoda", "Red Bull Racing", 22, "Japanese", 25, 77, 78, 76, 73, 77),
    "leclerc_2025": Driver("Charles Leclerc", "Ferrari", 16, "Monegasque", 28, 90, 82, 91, 92, 91),
    "hamilton_2025": Driver("Lewis Hamilton", "Ferrari", 44, "British", 40, 90, 98, 92, 95, 88),
    "russell_2025": Driver("George Russell", "Mercedes", 63, "British", 27, 91, 82, 93, 90, 91),
    "antonelli_2025": Driver("Andrea Kimi Antonelli", "Mercedes", 87, "Italian", 19, 77, 64, 80, 76, 78),
    "norris_2025": Driver("Lando Norris", "McLaren", 4, "British", 26, 91, 82, 91, 77, 94),
    "piastri_2025": Driver("Oscar Piastri", "McLaren", 81, "Australian", 24, 91, 74, 94, 84, 93),
    "alonso_2025": Driver("Fernando Alonso", "Aston Martin", 14, "Spanish", 44, 88, 99, 89, 85, 86),
    "stroll_2025": Driver("Lance Stroll", "Aston Martin", 18, "Canadian", 26, 77, 83, 77, 76, 76),
    "gasly_2025": Driver("Pierre Gasly", "Alpine", 10, "French", 29, 85, 82, 88, 86, 84),
    "doohan_2025": Driver("Jack Doohan", "Alpine", 5, "Australian", 21, 67, 58, 67, 66, 69),
    "hulkenberg_2025": Driver("Nico Hulkenberg", "Kick Sauber", 27, "German", 38, 85, 87, 87, 91, 83),
    "bortoleto_2025": Driver("Gabriel Bortoleto", "Kick Sauber", 20, "Brazilian", 20, 74, 63, 75, 78, 74),
    "lawson_2025": Driver("Liam Lawson", "Racing Bulls", 15, "New Zealander", 23, 72, 67, 79, 71, 70),
    "hadjar_2025": Driver("Isack Hadjar", "Racing Bulls", 38, "French", 19, 77, 64, 79, 79, 78),
    "albon_2025": Driver("Alexander Albon", "Williams", 23, "Thai", 29, 85, 82, 86, 80, 85),
    "sainz_2025": Driver("Carlos Sainz", "Williams", 55, "Spanish", 31, 86, 87, 90, 85, 84),
    "ocon_2025": Driver("Esteban Ocon", "Haas", 31, "French", 29, 83, 82, 84, 87, 82),
    "bearman_2025": Driver("Oliver Bearman", "Haas", 50, "British", 20, 75, 66, 79, 70, 74)
}
DRIVERS_2024 = {
    "verstappen_2024": Driver("Max Verstappen", "Red Bull Racing", 1, "Dutch", 26, 96, 85, 98, 94, 96),
    "alonso_2024":Driver("Fernando Alonso", "Aston Martin", 14, "Spanish", 42, 92, 99, 94, 81, 91),
    "sainz_2024":Driver("Carlos Sainz", "Ferrari", 55, "Spanish", 29, 89, 85, 93, 89, 88),
    "leclerc_2024":Driver("Charles Leclerc", "Ferrari", 16, "Monegasque", 26, 89, 78, 91, 90, 89),
    "norris_2024":Driver("Lando Norris", "McLaren", 4, "British", 24, 89, 78, 89, 85, 90),
    "hamilton_2024":Driver("Lewis Hamilton", "Mercedes", 44, "British", 39, 89, 97, 90, 92, 87),
    "russell_2024":Driver("George Russell", "Mercedes", 63, "British", 26, 87, 78, 87, 84, 88),
    "perez_2024":Driver("Sergio Perez", "Red Bull Racing", 11, "Mexican", 34, 87, 91, 93, 79, 85),
    "albon_2024":Driver("Alexander Albon", "Williams", 23, "Thai", 27, 85, 77, 83, 79, 87),
    "piastri_2024":Driver("Oscar Piastri", "McLaren", 81, "Australian", 22, 84, 62, 85, 81, 86),
    "gasly_2024":Driver("Pierre Gasly", "Alpine", 10, "French", 28, 84, 79, 85, 78, 85),
    "ocon_2024":Driver("Esteban Ocon", "Alpine", 31, "French", 27, 83, 79, 83, 80, 83),
    "ricciardo_2024":Driver("Daniel Ricciardo", "Visa Cash App RB", 3, "Australian", 34, 82, 89, 81, 85, 82),
    "hulkenberg_2024":Driver("Nico Hulkenberg", "Haas", 27, "German", 36, 82, 85, 82, 85, 81),
    "bottas_2024":Driver("Valtteri Bottas", "Stake F1 Team Kick Sauber", 77, "Finnish", 34, 81, 88, 72, 97, 83),
    "tsunoda_2024":Driver("Yuki Tsunoda", "Visa Cash App RB", 22, "Japanese", 23, 81, 72, 74, 77, 86),
    "magnussen_2024":Driver("Kevin Magnussen", "Haas", 20, "Danish", 31, 80, 82, 75, 79, 82),
    "stroll_2024":Driver("Lance Stroll", "Aston Martin", 18, "Canadian", 25, 80, 80, 83, 79, 79),
    "zhou_2024":Driver("Zhou Guanyu", "Stake F1 Team Kick Sauber", 24, "Chinese", 24, 80, 68, 78, 82, 83),
    "sargeant_2024":Driver("Logan Sargeant", "Williams", 2, "American", 23, 70, 62, 68, 75, 72),
}


# ---- new: DRIVERS for 2023 ----
DRIVERS_2023 = {
    "verstappen_2023": Driver("Max Verstappen", "Red Bull Racing", 1, "Dutch", 25, 96, 86, 98, 84, 98),
    "alonso_2023": Driver("Fernando Alonso", "Aston Martin", 14, "Spanish", 41, 93, 99, 95, 78, 93),
    "hamilton_2023": Driver("Lewis Hamilton", "Mercedes", 44, "British", 38, 92, 98, 95, 84, 91),
    "sainz_2023": Driver("Carlos Sainz", "Ferrari", 55, "Spanish", 28, 90, 86, 96, 82, 88),
    "leclerc_2023": Driver("Charles Leclerc", "Ferrari", 16, "Monegasque", 25, 90, 79, 94, 82, 90),
    "norris_2023": Driver("Lando Norris", "McLaren", 4, "British", 23, 88, 79, 90, 78, 90),
    "russell_2023": Driver("George Russell", "Mercedes", 63, "British", 25, 87, 79, 88, 80, 89),
    "perez_2023": Driver("Sergio Perez", "Red Bull Racing", 11, "Mexican", 33, 87, 92, 94, 83, 84),
    "albon_2023": Driver("Alexander Albon", "Williams", 23, "Thai", 26, 86, 78, 82, 76, 90),
    "gasly_2023": Driver("Pierre Gasly", "Alpine", 10, "French", 27, 86, 80, 88, 75, 87),
    "ocon_2023": Driver("Esteban Ocon", "Alpine", 31, "French", 26, 85, 80, 91, 76, 83),
    "piastri_2023": Driver("Oscar Piastri", "McLaren", 81, "Australian", 21, 85, 63, 87, 84, 86),
    "ricciardo_2023": Driver("Daniel Ricciardo", "AlphaTauri", 3, "Australian", 33, 84, 91, 82, 84, 84),
    "tsunoda_2023": Driver("Yuki Tsunoda", "AlphaTauri", 22, "Japanese", 22, 83, 73, 77, 74, 88),
    "bottas_2023": Driver("Valtteri Bottas", "Alfa Romeo", 77, "Finnish", 33, 81, 89, 79, 89, 81),
    "zhou_2023": Driver("Zhou Guanyu", "Alfa Romeo", 24, "Chinese", 23, 81, 69, 78, 79, 85),
    "stroll_2023": Driver("Lance Stroll", "Aston Martin", 18, "Canadian", 24, 80, 81, 86, 77, 78),
    "hulkenberg_2023": Driver("Nico Hulkenberg", "Haas", 27, "German", 35, 80, 86, 80, 81, 79),
    "magnussen_2023": Driver("Kevin Magnussen", "Haas", 20, "Danish", 30, 78, 83, 68, 80, 82),
    "sargeant_2023": Driver("Logan Sargeant", "Williams", 2, "American", 22, 69, 64, 68, 74, 70),
}

DRIVER_CODE = {
    "Max Verstappen":"VER","Lando Norris":"NOR","Oscar Piastri":"PIA","George Russell":"RUS",
    "Lewis Hamilton":"HAM","Charles Leclerc":"LEC","Fernando Alonso":"ALO","Carlos Sainz":"SAI",
    "Nico Hulkenberg":"HUL","Alexander Albon":"ALB","Pierre Gasly":"GAS","Esteban Ocon":"OCO",
    "Andrea Kimi Antonelli":"ANT","Isack Hadjar":"HAD","Yuki Tsunoda":"TSU","Lance Stroll":"STR",
    "Oliver Bearman":"BEA","Gabriel Bortoleto":"BOR","Liam Lawson":"LAW","Jack Doohan":"DOO",
    "Sergio Perez":"PER","Daniel Ricciardo":"RIC","Valtteri Bottas":"BOT",
    "Zhou Guanyu":"ZHO","Kevin Magnussen":"MAG","Logan Sargeant":"SAR"
}


def _drivers_dict_for_year(year: int | None = 2025):
    """Return the driver dict for a specific year or merged dict for year=None."""
    year_map = {
        2025: DRIVERS_2025,
        2024: DRIVERS_2024,
        2023: DRIVERS_2023
    }
    if year is None:
        merged = {}
        for d in year_map.values():
            merged.update(d)
        return merged
    try:
        return year_map[year]
    except KeyError:
        raise KeyError(f"No driver data for year {year}")

def get_driver_by_name(name: str, year: int | None = 2025):
    """Get a driver by their full or partial name. Search a year or all years (year=None)."""
    name_l = name.lower()
    for driver_id, driver in _drivers_dict_for_year(year).items():
        if name_l in driver.name.lower():
            return driver
    return None

def get_all_drivers(year: int | None = 2025):
    """Return all Driver objects for a given year (default 2025) or across all years if year=None."""
    return list(_drivers_dict_for_year(year).values())

def get_drivers_by_team(team_name: str, year: int | None = 2025):
    """Get all drivers from a specific team for a given year (case-insensitive)."""
    team_name_l = team_name.lower()
    return [driver for driver in _drivers_dict_for_year(year).values() if team_name_l in (driver.team or "").lower()]

# Used to match with FastF1 pipeline for later use
def driver_ratings_df(year: int = 2025) -> pd.DataFrame:
    """
    Return a driver ratings DataFrame for a given year (2023, 2024, 2025).
    Defaults to 2025 for backward compatibility.
    """
    year_map = {
        2025: DRIVERS_2025,
        2024: DRIVERS_2024,
        2023: DRIVERS_2023
    }
    drivers = year_map.get(year)
    if drivers is None:
        raise KeyError(f"No driver data for year {year}")

    rows = []
    for d in drivers.values():
        code = DRIVER_CODE.get(d.name)
        if not code:
            raise KeyError(f"[drivers] Missing DRIVER_CODE for '{d.name}'")
        rows.append({
            "Driver": code.upper(),
            "driver_name": d.name,
            "team_name": d.team,
            "rating_overall": int(d.overall_rating),
            "rating_awareness": int(d.awareness),
            "rating_experience": int(d.experience),
            "rating_pace": int(d.pace),
            "rating_racecraft": int(d.racecraft),
        })
    return pd.DataFrame(rows)

def validate_driver_table(df: pd.DataFrame) -> None:
    """
    Fail-fast sanity checks for your driver ratings table.
    What it enforces:
      - Every row must have a valid 3-letter driver code (no NaNs).
      - Driver codes must be unique (prevents many-to-many merges later).
      - All rating columns must have values within [0, 99] (F1 game scale).
    Raises:
      AssertionError or ValueError with a helpful message if something is off.
    """
    # Ensure every row has a driver code (NaN here would cause rows to drop or
    # produce nulls after merging with FastF1 data).
    assert df["Driver"].notna().all(), "Found NA in Driver code"
    # Ensure there is exactly one row per driver code; duplicates would create
    # a many-to-many merge and duplicate event rows downstream.
    assert df["Driver"].is_unique, "Duplicate Driver codes"
    # Check each rating column is within the expected 0–99 range.
    # If any value is outside, surface the offending rows so you can fix typos.
    for col in ["rating_overall", "rating_awareness", "rating_experience", "rating_pace", "rating_racecraft"]:
        vals = df[col]
        bad = ~vals.between(0, 99)  # F1 game ratings are 0..99
        if bad.any():
            bad_rows = df.loc[bad, ["Driver", "driver_name", col]]
            raise ValueError(f"Out-of-range values in {col}:\n{bad_rows}")
