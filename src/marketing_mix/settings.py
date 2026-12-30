"""All settings that are used in more than one place, with where they come from."""

from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("MIX_HOME", Path(__file__).resolve().parents[2]))
RAW = Path(os.environ.get("MIX_DATA", HOME / "data" / "raw"))  # holds the folders dominicks and complete_journey
STORES = Path(os.environ.get("MIX_STORES", RAW / "dominicks"))  # the two files about the stores: ccount_stata.zip and demo_stata.zip
REPORTS = Path(os.environ.get("MIX_REPORTS", HOME / "reports"))
ARTIFACTS = Path(os.environ.get("MIX_ARTIFACTS", HOME / "artifacts"))
SQL = Path(__file__).resolve().parents[2] / "sql"
SEED = 7
WORKERS = int(os.environ.get("MIX_WORKERS", 2))  # how many categories are read side by side
MEMORY = os.environ.get("MIX_MEMORY", "800MB")  # and how much memory each of them may take

FIRST_DAY = "1989-09-14"  # week 1 of the manual begins on this Thursday

CATEGORIES = {
    "ana": "Painkillers", "ber": "Beer", "bjc": "Bottled juice", "cer": "Cereals", "che": "Cheese", "cig": "Cigarettes", "coo": "Cookies",
    "cra": "Crackers", "cso": "Canned soup", "did": "Dish detergent", "fec": "Front-end candies", "frd": "Frozen dinners", "fre": "Frozen entrees",
    "frj": "Frozen juice", "fsf": "Fabric softener", "gro": "Grooming products", "lnd": "Laundry detergent", "oat": "Oatmeal", "ptw": "Paper towels",
    "rfj": "Refrigerated juice", "sdr": "Soft drinks", "sha": "Shampoo", "sna": "Snack crackers", "soa": "Soap", "tbr": "Toothbrushes",
    "tna": "Canned tuna", "tpa": "Toothpaste", "tti": "Toilet tissue",
}  # fmt: skip

# Cleaning
TYPING_ERROR = 4.0  # a price this many times above or below the usual price of the same product in the same year
THIN_WEEK = 0.6  # a store-week that sold less than this share of its usual week, compared with the other stores
FEW_PRODUCTS = 0.6  # a category-week with less than this share of the products that are usual around it has lost part of its records
WEEKS_TO_COUNT = 26  # a product enters the price index of a year when it was sold in at least this many weeks of it
STORES_TO_COMPARE = 40  # and a price is compared between stores when at least this many sold the product that week
