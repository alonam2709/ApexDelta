"""
F1 Teams data for 2023-2025 seasons with team characteristics and ratings.
Used for team-based features in the qualifying prediction model.
"""
import pandas as pd
from typing import Dict, List, Optional


class Team:
    """F1 Team with characteristics relevant for prediction modeling."""
    
    def __init__(self, name: str, full_name: str, country: str, color: str,
                 constructor_rating: int, reliability: int, development: int,
                 qualifying_strength: int, race_pace: int):
        self.name = name                          # Short name (e.g. "Red Bull Racing")
        self.full_name = full_name                # Official name (e.g. "Oracle Red Bull Racing")
        self.country = country                    # Base country
        self.color = color                        # Team color (hex)
        self.constructor_rating = constructor_rating  # Overall constructor strength (0-99)
        self.reliability = reliability            # Reliability rating (0-99)
        self.development = development            # In-season development capability (0-99)
        self.qualifying_strength = qualifying_strength  # Qualifying pace (0-99)
        self.race_pace = race_pace               # Race pace (0-99)
    
    def __str__(self):
        return f"{self.name} ({self.country})"


# 2025 F1 Teams with realistic ratings
TEAMS_2025 = {
    "red_bull": Team("Red Bull Racing", "Oracle Red Bull Racing", "Austria", "#3671C6", 95, 92, 88, 94, 93),
    "ferrari": Team("Ferrari", "Scuderia Ferrari", "Italy", "#F91536", 92, 85, 90, 91, 89),
    "mercedes": Team("Mercedes", "Mercedes-AMG PETRONAS F1 Team", "Germany", "#6CD3BF", 90, 88, 87, 89, 88),
    "mclaren": Team("McLaren", "McLaren F1 Team", "United Kingdom", "#F58020", 93, 90, 92, 95, 91),
    "aston_martin": Team("Aston Martin", "Aston Martin Aramco F1 Team", "United Kingdom", "#358C75", 82, 83, 85, 80, 81),
    "alpine": Team("Alpine", "BWT Alpine F1 Team", "France", "#2293D1", 78, 75, 79, 77, 76),
    "kick_sauber": Team("Kick Sauber", "Stake F1 Team Kick Sauber", "Switzerland", "#52E252", 74, 72, 76, 73, 75),
    "racing_bulls": Team("Racing Bulls", "Visa Cash App RB Formula One Team", "Italy", "#6692FF", 76, 78, 77, 75, 77),
    "williams": Team("Williams", "Williams Racing", "United Kingdom", "#64C4FF", 79, 74, 80, 78, 77),
    "haas": Team("Haas", "MoneyGram Haas F1 Team", "United States", "#B6BABD", 77, 70, 75, 76, 78)
}

# 2024 F1 Teams
TEAMS_2024 = {
    "red_bull": Team("Red Bull Racing", "Oracle Red Bull Racing", "Austria", "#3671C6", 97, 94, 90, 96, 95),
    "ferrari": Team("Ferrari", "Scuderia Ferrari", "Italy", "#F91536", 89, 82, 87, 88, 86),
    "mercedes": Team("Mercedes", "Mercedes-AMG PETRONAS F1 Team", "Germany", "#6CD3BF", 87, 85, 84, 86, 85),
    "mclaren": Team("McLaren", "McLaren F1 Team", "United Kingdom", "#F58020", 91, 88, 90, 93, 89),
    "aston_martin": Team("Aston Martin", "Aston Martin Aramco F1 Team", "United Kingdom", "#358C75", 80, 81, 83, 78, 79),
    "alpine": Team("Alpine", "BWT Alpine F1 Team", "France", "#2293D1", 76, 73, 77, 75, 74),
    "kick_sauber": Team("Kick Sauber", "Stake F1 Team Kick Sauber", "Switzerland", "#52E252", 72, 70, 74, 71, 73),
    "visa_cashapp_rb": Team("Visa Cash App RB", "Visa Cash App RB Formula One Team", "Italy", "#6692FF", 74, 76, 75, 73, 75),
    "williams": Team("Williams", "Williams Racing", "United Kingdom", "#64C4FF", 77, 72, 78, 76, 75),
    "haas": Team("Haas", "MoneyGram Haas F1 Team", "United States", "#B6BABD", 75, 68, 73, 74, 76)
}

# 2023 F1 Teams
TEAMS_2023 = {
    "red_bull": Team("Red Bull Racing", "Oracle Red Bull Racing", "Austria", "#3671C6", 98, 96, 92, 97, 96),
    "ferrari": Team("Ferrari", "Scuderia Ferrari", "Italy", "#F91536", 86, 79, 84, 85, 83),
    "mercedes": Team("Mercedes", "Mercedes-AMG PETRONAS F1 Team", "Germany", "#6CD3BF", 84, 82, 81, 83, 82),
    "mclaren": Team("McLaren", "McLaren F1 Team", "United Kingdom", "#F58020", 88, 85, 87, 90, 86),
    "aston_martin": Team("Aston Martin", "Aston Martin Aramco F1 Team", "United Kingdom", "#358C75", 87, 88, 90, 85, 86),
    "alpine": Team("Alpine", "BWT Alpine F1 Team", "France", "#2293D1", 74, 71, 75, 73, 72),
    "alfa_romeo": Team("Alfa Romeo", "Alfa Romeo F1 Team Stake", "Switzerland", "#C92D4B", 70, 68, 72, 69, 71),
    "alphatauri": Team("AlphaTauri", "Scuderia AlphaTauri", "Italy", "#5E8FAA", 72, 74, 73, 71, 73),
    "williams": Team("Williams", "Williams Racing", "United Kingdom", "#64C4FF", 75, 70, 76, 74, 73),
    "haas": Team("Haas", "MoneyGram Haas F1 Team", "United States", "#B6BABD", 73, 66, 71, 72, 74)
}


def _teams_dict_for_year(year: int) -> Dict[str, Team]:
    """Get teams dictionary for specified year."""
    if year == 2025:
        return TEAMS_2025
    elif year == 2024:
        return TEAMS_2024
    elif year == 2023:
        return TEAMS_2023
    else:
        # Fallback to latest year
        return TEAMS_2025


def get_team_by_name(name: str, year: int = 2025) -> Optional[Team]:
    """Get team by partial name match."""
    name_lower = name.lower()
    teams = _teams_dict_for_year(year)
    
    for team in teams.values():
        if (name_lower in team.name.lower() or 
            name_lower in team.full_name.lower()):
            return team
    return None


def get_all_teams(year: int = 2025) -> List[Team]:
    """Get all teams for specified year."""
    return list(_teams_dict_for_year(year).values())


def team_ratings_df(year: int = 2025) -> pd.DataFrame:
    """
    Return team ratings as DataFrame for merging with qualifying data.
    Columns: TeamName, team_constructor_rating, team_reliability, etc.
    """
    teams = _teams_dict_for_year(year)
    rows = []
    
    for team in teams.values():
        rows.append({
            "TeamName": team.name,
            "team_full_name": team.full_name,
            "team_country": team.country,
            "team_color": team.color,
            "team_constructor_rating": team.constructor_rating,
            "team_reliability": team.reliability,
            "team_development": team.development,
            "team_qualifying_strength": team.qualifying_strength,
            "team_race_pace": team.race_pace
        })
    
    return pd.DataFrame(rows)


def normalize_team_name(fastf1_team_name: str) -> str:
    """
    Normalize FastF1 team names to match our standardized team names.
    FastF1 sometimes uses different naming conventions.
    """
    name_mapping = {
        # 2025 mappings
        "Oracle Red Bull Racing": "Red Bull Racing",
        "Scuderia Ferrari": "Ferrari",
        "Mercedes-AMG PETRONAS F1 Team": "Mercedes",
        "McLaren F1 Team": "McLaren",
        "Aston Martin Aramco F1 Team": "Aston Martin",
        "BWT Alpine F1 Team": "Alpine",
        "Stake F1 Team Kick Sauber": "Kick Sauber",
        "Visa Cash App RB Formula One Team": "Racing Bulls",
        "Williams Racing": "Williams",
        "MoneyGram Haas F1 Team": "Haas",
        
        # 2024 mappings
        "Visa Cash App RB": "Racing Bulls",
        "RB": "Racing Bulls",
        
        # 2023 mappings
        "Alfa Romeo": "Kick Sauber",
        "Alfa Romeo F1 Team Stake": "Kick Sauber",
        "AlphaTauri": "Racing Bulls",
        "Scuderia AlphaTauri": "Racing Bulls",
        
        # Common variations
        "Red Bull": "Red Bull Racing",
        "Aston Martin": "Aston Martin",
        "Alpine F1 Team": "Alpine",
        "Mercedes": "Mercedes",
        "McLaren": "McLaren",
        "Scuderia Ferrari HP": "Ferrari"
    }
    
    return name_mapping.get(fastf1_team_name, fastf1_team_name)


def validate_team_table(df: pd.DataFrame) -> None:
    """
    Validate team ratings DataFrame for data integrity.
    Similar to driver validation but for teams.
    """
    assert "TeamName" in df.columns, "Missing TeamName column"
    assert df["TeamName"].notna().all(), "Found NA in TeamName"
    assert df["TeamName"].is_unique, "Duplicate TeamName entries"
    
    rating_cols = [c for c in df.columns if c.startswith("team_") and "rating" in c]
    for col in rating_cols:
        assert df[col].between(0, 99).all(), f"{col} values must be 0-99"


# Team performance characteristics for advanced features
TEAM_CHARACTERISTICS = {
    "qualifying_specialists": ["McLaren", "Ferrari"],  # Teams historically strong in qualifying
    "development_leaders": ["Red Bull Racing", "McLaren", "Ferrari"],  # Strong in-season development
    "reliability_leaders": ["Red Bull Racing", "Mercedes"],  # Most reliable power units/chassis
    "street_circuit_specialists": ["Red Bull Racing", "Ferrari"],  # Monaco, Singapore, etc.
    "high_speed_specialists": ["Red Bull Racing", "McLaren"],  # Monza, Spa, etc.
}


def get_team_characteristics(team_name: str) -> Dict[str, bool]:
    """
    Return binary features indicating team specializations.
    Useful for track-specific modeling.
    """
    characteristics = {}
    for char_type, teams in TEAM_CHARACTERISTICS.items():
        characteristics[f"is_{char_type}"] = team_name in teams
    return characteristics
