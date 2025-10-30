# app.py
"""
Streamlit Daily Nutrition and Mood Analytics Dashboard
- Enter food descriptions (free text) and optional mood text
- App estimates nutrition (basic local lookup + parser fallback)
- Performs simple mood classification (positive/neutral/negative) using TextBlob
- Stores entries to CSV and shows analytics (calories, macros, mood trends)
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
import re
import os
from textblob import TextBlob
import plotly.express as px

# ---------------------------
# Configuration & constants
# ---------------------------
DATA_DIR = "data"
DATA_FILE = os.path.join(DATA_DIR, "entries.csv")
SAMPLE_DATA = [
    # sample entries for first-run/demo (datetime, food, mood_text, calories, protein, carbs, fat, fiber, sugar, mood_label)
    {
        "timestamp": (datetime.now()).isoformat(),
        "food_text": "2 eggs, 1 slice of whole wheat bread, 1 cup milk",
        "mood_text": "Feeling energetic and focused",
        "calories": 450,
        "protein_g": 28,
        "carbs_g": 30,
        "fat_g": 20,
        "fiber_g": 4,
        "sugar_g": 12,
        "mood_label": "positive"
    }
]

# Basic nutrition lookup per common item (per serving). Values are approximate.
# Source: rough average values — use as fallback / demo only.
NUTRITION_LOOKUP = {
    "egg": {"calories": 78, "protein_g": 6.0, "carbs_g": 0.6, "fat_g": 5.0, "fiber_g": 0.0, "sugar_g": 0.0, "serving_desc": "1 large"},
    "eggs": {"calories": 78, "protein_g": 6.0, "carbs_g": 0.6, "fat_g": 5.0, "fiber_g": 0.0, "sugar_g": 0.0, "serving_desc": "1 large"},
    "bread": {"calories": 80, "protein_g": 4.0, "carbs_g": 14.0, "fat_g": 1.0, "fiber_g": 2.0, "sugar_g": 1.5, "serving_desc": "1 slice"},
    "whole wheat bread": {"calories": 80, "protein_g": 4.0, "carbs_g": 14.0, "fat_g": 1.0, "fiber_g": 2.0, "sugar_g": 1.5, "serving_desc": "1 slice"},
    "milk": {"calories": 122, "protein_g": 8.0, "carbs_g": 12.0, "fat_g": 5.0, "fiber_g": 0.0, "sugar_g": 12.0, "serving_desc": "1 cup (240ml)"},
    "banana": {"calories": 105, "protein_g": 1.3, "carbs_g": 27.0, "fat_g": 0.3, "fiber_g": 3.1, "sugar_g": 14.4, "serving_desc": "1 medium"},
    "apple": {"calories": 95, "protein_g": 0.5, "carbs_g": 25.0, "fat_g": 0.3, "fiber_g": 4.4, "sugar_g": 19.0, "serving_desc": "1 medium"},
    "rice": {"calories": 206, "protein_g": 4.3, "carbs_g": 45.0, "fat_g": 0.4, "fiber_g": 0.6, "sugar_g": 0.1, "serving_desc": "1 cup cooked"},
    "chicken breast": {"calories": 165, "protein_g": 31.0, "carbs_g": 0.0, "fat_g": 3.6, "fiber_g": 0.0, "sugar_g": 0.0, "serving_desc": "100g"},
    "salad": {"calories": 33, "protein_g": 2.0, "carbs_g": 6.0, "fat_g": 0.5, "fiber_g": 2.8, "sugar_g": 2.5, "serving_desc": "1 cup"},
    "oatmeal": {"calories": 158, "protein_g": 6.0, "carbs_g": 27.0, "fat_g": 3.2, "fiber_g": 4.0, "sugar_g": 1.0, "serving_desc": "1 cup cooked"},
    "butter": {"calories": 102, "protein_g": 0.1, "carbs_g": 0.0, "fat_g": 11.5, "fiber_g": 0.0, "sugar_g": 0.0, "serving_desc": "1 tbsp"},
    "cheese": {"calories": 113, "protein_g": 7.0, "carbs_g": 0.9, "fat_g": 9.3, "fiber_g": 0.0, "sugar_g": 0.1, "serving_desc": "1 oz"},
    # add more items as needed for better coverage
}

# Default/fallback per-serving if unknown (very rough)
DEFAULT_ITEM = {"calories": 150, "protein_g": 5.0, "carbs_g": 20.0, "fat_g": 7.0, "fiber_g": 2.0, "sugar_g": 5.0, "serving_desc": "1 serving"}

# ---------------------------
# Utilities
# ---------------------------

def ensure_data_file():
    """Ensure data directory and CSV exist; if not, create with sample entries."""
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATA_FILE):
        df = pd.DataFrame(SAMPLE_DATA)
        df.to_csv(DATA_FILE, index=False)

def load_entries() -> pd.DataFrame:
    """Load stored entries (or empty df)."""
    ensure_data_file()
    df = pd.read_csv(DATA_FILE, parse_dates=["timestamp"])
    return df

def save_entry(entry: dict):
    """Append a single entry (dict) to CSV."""
    ensure_data_file()
    df = load_entries()
    df = df.append(entry, ignore_index=True)
    # ensure timestamp column type and save
    df.to_csv(DATA_FILE, index=False)

def parse_food_description(food_text: str):
    """
    Parse the food text into tokens (very simple):
    - Split on commas or 'and'
    - Try to capture quantity (like '2 eggs', '1 slice bread')
    - For each token, attempt to match a key from NUTRITION_LOOKUP.
    Returns list of (item_name, multiplier) pairs.
    """
    tokens = re.split(r',|\band\b', food_text.lower())
    items = []
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        # find a number at start or like '2 eggs' or '1/2 cup'
        qty = 1.0
        # fractions like 1/2
        frac_match = re.match(r'^\s*(\d+)\s*/\s*(\d+)\s*(.*)', tok)
        if frac_match:
            num = int(frac_match.group(1))
            den = int(frac_match.group(2))
            qty = num / den
            rest = frac_match.group(3).strip()
            item_name = rest
        else:
            m = re.match(r'^\s*(\d+(\.\d+)?)\s*(cup|cups|slice|slices|tbsp|tablespoon|tsp|kg|g|oz|ml)?\s*(.*)', tok)
            if m and m.group(4):
                # numeric prefix present: take the rest as name
                qty_raw = m.group(1)
                try:
                    qty = float(qty_raw)
                except:
                    qty = 1.0
                item_name = m.group(4).strip()
            else:
                # try to find number after like 'two eggs' (rare) — skip for now
                item_name = tok

        # normalize item name: remove words like 'a', 'one', 'large', 'medium'
        item_name = re.sub(r'\b(a|an|one|two|three|large|medium|small|cup|cups|slice|slices|pieces|piece)\b', '', item_name)
        item_name = item_name.strip()
        # try to match a lookup key
        matched_key = None
        for key in NUTRITION_LOOKUP.keys():
            if key in item_name:
                matched_key = key
                break
        if matched_key is None:
            # fallback: try exact token w/o quantity
            cleaned = re.sub(r'[^a-z ]', '', item_name).strip()
            matched_key = cleaned if cleaned in NUTRITION_LOOKUP else None

        items.append({"raw": tok, "name": item_name, "matched_key": matched_key, "qty": qty if qty>0 else 1.0})
    return items

def estimate_nutrition_from_parsed(parsed_items):
    """Estimate total nutrition from parsed items using lookup table and quantities."""
    totals = {"calories": 0, "protein_g": 0, "carbs_g": 0, "fat_g": 0, "fiber_g": 0, "sugar_g": 0}
    details = []
    for it in parsed_items:
        key = it["matched_key"]
        qty = it["qty"]
        if key and key in NUTRITION_LOOKUP:
            base = NUTRITION_LOOKUP[key]
            # assume qty is number of servings (approx)
            item_vals = {k: float(base[k]) * qty for k in totals.keys()}
            details.append({"item": it["raw"], "matched": key, **item_vals})
            for k in totals:
                totals[k] += item_vals[k]
        else:
            # unknown item: use default estimate scaled by qty
            item_vals = {k: float(DEFAULT_ITEM[k]) * it["qty"] for k in totals.keys()}
            details.append({"item": it["raw"], "matched": None, **item_vals})
            for k in totals:
                totals[k] += item_vals[k]
    # round values
    for k in totals:
        totals[k] = round(totals[k], 1)
    return totals, details

def classify_mood(mood_text: str) -> str:
    """Simple mood classification using TextBlob polarity."""
    if not mood_text or str(mood_text).strip()=="":
        return "neutral"
    tb = TextBlob(mood_text)
    polarity = tb.sentiment.polarity  # -1 to 1
    if polarity > 0.15:
        return "positive"
    elif polarity < -0.15:
        return "negative"
    else:
        return "neutral"

# ---------------------------
# Streamlit UI
# ---------------------------

st.set_page_config(page_title="Daily Nutrition & Mood Analytics", page_icon="🥗", layout="wide")

# Top-level header
st.title("Daily Nutrition & Mood Analytics Dashboard")
st.markdown("Log your meals, automatically estimate nutrition, track your mood, and visualize daily/weekly trends.")

# Sidebar controls
st.sidebar.header("Navigation")
tab = st.sidebar.radio("Go to", ["Add Entry", "Analytics Dashboard", "History", "Settings"])

# Load data
df_entries = load_entries()

# ---------------------------
# Add Entry Tab
# ---------------------------
if tab == "Add Entry":
    st.header("Add Food Entry")
    with st.form("entry_form"):
        col1, col2 = st.columns([3,1])
        with col1:
            food_text = st.text_area("What did you eat? (Describe, e.g., '2 eggs, 1 slice bread, 1 cup milk')", height=120)
            mood_text = st.text_input("Optional: How do you feel? (short description)")
            note = st.text_area("Optional note (e.g., where/how you ate)", height=80)
        with col2:
            meal_label = st.selectbox("Meal", ["Breakfast", "Lunch", "Snack", "Dinner", "Other"])
            entry_time = st.time_input("Entry time", value=datetime.now().time())
            add_button = st.form_submit_button("Add Entry")

    if add_button:
        if not food_text or str(food_text).strip()=="":
            st.error("Please enter what you ate.")
        else:
            # parse + estimate
            parsed = parse_food_description(food_text)
            totals, details = estimate_nutrition_from_parsed(parsed)
            mood_label = classify_mood(mood_text)
            timestamp = datetime.combine(date.today(), entry_time)
            entry = {
                "timestamp": timestamp.isoformat(),
                "food_text": food_text,
                "mood_text": mood_text,
                "calories": totals["calories"],
                "protein_g": totals["protein_g"],
                "carbs_g": totals["carbs_g"],
                "fat_g": totals["fat_g"],
                "fiber_g": totals["fiber_g"],
                "sugar_g": totals["sugar_g"],
                "mood_label": mood_label,
                "meal": meal_label,
                "note": note
            }
            save_entry(entry)
            st.success(f"Entry saved — estimated {totals['calories']} kcal, mood: {mood_label}")
            st.info("Nutrition breakdown (approx):")
            st.table(pd.DataFrame(details))

# ---------------------------
# Analytics Dashboard Tab
# ---------------------------
elif tab == "Analytics Dashboard":
    st.header("Analytics Dashboard")
    if df_entries.empty:
        st.info("No entries found. Add entries first in 'Add Entry' tab.")
    else:
        # Ensure timestamp is datetime
        df = df_entries.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['date'] = df['timestamp'].dt.date

        # Filters
        st.sidebar.subheader("Filters")
        unique_dates = sorted(df['date'].unique(), reverse=True)
        date_filter = st.sidebar.selectbox("Date for daily view", options=unique_dates, index=0 if unique_dates else 0)
        days_range = st.sidebar.slider("Days to include in trend charts", min_value=3, max_value=30, value=14)

        # Dashboard metrics (for selected date)
        df_day = df[df['date'] == date_filter]
        total_cal = df_day['calories'].sum()
        total_prot = df_day['protein_g'].sum()
        total_carbs = df_day['carbs_g'].sum()
        total_fat = df_day['fat_g'].sum()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total calories (selected day)", f"{total_cal:.0f} kcal")
        col2.metric("Protein (g)", f"{total_prot:.0f} g")
        col3.metric("Carbs (g)", f"{total_carbs:.0f} g")
        col4.metric("Fat (g)", f"{total_fat:.0f} g")

        st.markdown("#### Daily calorie breakdown (by entry)")
        if not df_day.empty:
            fig_bar = px.bar(df_day.sort_values("timestamp"), x="timestamp", y="calories",
                             hover_data=["food_text", "meal"], labels={"timestamp":"Time", "calories":"kcal"})
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.write("No entries for this day.")

        st.markdown("#### Macro-nutrient distribution (selected day)")
        macro_vals = {
            "Protein": total_prot,
            "Carbs": total_carbs,
            "Fat": total_fat
        }
        if sum(macro_vals.values()) > 0:
            fig_pie = px.pie(names=list(macro_vals.keys()), values=list(macro_vals.values()), title="Macros (g)")
            st.plotly_chart(fig_pie, use_container_width=True)
        else:
            st.write("No macro data available for the selected day.")

        # Mood trend
        st.markdown("#### Mood trend (last N days)")
        df_trend = df.sort_values("timestamp").copy()
        last_date = df_trend['date'].max()
        min_date = last_date - pd.Timedelta(days=days_range)
        df_trend = df_trend[df_trend['date'] >= min_date]
        if not df_trend.empty:
            # compute numeric mood score: positive=1, neutral=0, negative=-1
            mood_map = {"positive": 1, "neutral": 0, "negative": -1}
            df_trend['mood_score'] = df_trend['mood_label'].map(mood_map).fillna(0)
            # average daily mood
            mood_daily = df_trend.groupby('date')['mood_score'].mean().reset_index()
            fig_line = px.line(mood_daily, x='date', y='mood_score', labels={"date":"Date", "mood_score":"Avg mood score"}, title="Average daily mood")
            st.plotly_chart(fig_line, use_container_width=True)
            st.markdown("Mood legend: positive > 0, neutral ≈ 0, negative < 0")
        else:
            st.write("Not enough mood data for trend.")

        # Weekly summary: most frequent mood
        st.markdown("#### Weekly summary")
        last_week = df[df['timestamp'] >= (pd.Timestamp.now() - pd.Timedelta(days=7))]
        if not last_week.empty:
            most_freq_mood = last_week['mood_label'].mode().iloc[0]
            avg_cal_week = last_week.groupby('date')['calories'].sum().mean()
            st.write(f"- Most frequent mood this week: **{most_freq_mood}**")
            st.write(f"- Average daily calories (past 7 days): **{avg_cal_week:.0f} kcal**")
        else:
            st.write("No data in the past 7 days.")

# ---------------------------
# History Tab
# ---------------------------
elif tab == "History":
    st.header("All Entries / History")
    if df_entries.empty:
        st.info("No entries found. Add some food entries.")
    else:
        df = df_entries.copy()
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values("timestamp", ascending=False)
        # Filter by date range
        min_date = df['timestamp'].min().date()
        max_date = df['timestamp'].max().date()
        dr = st.date_input("Date range", value=(max_date, max_date), min_value=min_date, max_value=max_date)
        if isinstance(dr, tuple) and len(dr) == 2:
            start, end = dr
            mask = (df['timestamp'].dt.date >= start) & (df['timestamp'].dt.date <= end)
            df_sel = df[mask]
        else:
            df_sel = df
        st.dataframe(df_sel.reset_index(drop=True), use_container_width=True)
        # allow CSV download
        csv = df_sel.to_csv(index=False).encode('utf-8')
        st.download_button("Download CSV (selected)", csv, file_name="nutrition_history.csv", mime="text/csv")

# ---------------------------
# Settings Tab
# ---------------------------
elif tab == "Settings":
    st.header("Settings & Data")
    st.write("You can manage local data here.")
    st.markdown("**Data file location:** " + DATA_FILE)
    if st.button("Reset data to sample (delete existing)"):
        if os.path.exists(DATA_FILE):
            os.remove(DATA_FILE)
        ensure_data_file()
        st.success("Data reset to sample entries.")
    if st.button("Show raw data file contents"):
        df = load_entries()
        st.write(f"{len(df)} entries")
        st.dataframe(df)
    st.markdown("**About**")
    st.write("This app uses a small local nutrition lookup table and simple TextBlob polarity for mood classification. It is a demo / starting point — extend the lookup table or integrate a nutrition API and a more advanced mood model for production use.")

# End of app
