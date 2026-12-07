import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq


st.set_page_config(page_title="Crop Yield Field Advisor", page_icon="🌱", layout="wide")
load_dotenv()

DATA_FILE = Path(__file__).with_name("crop_yield.csv")
REQUIRED_COLUMNS = {
    "farm_id",
    "district",
    "crop",
    "season",
    "rainfall_mm",
    "fertilizer_kg",
    "yield_qtl",
}
LANGUAGES = {"Tamil": "Tamil", "Hindi": "Hindi"}


@st.cache_data
def load_farm_data():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Could not find the crop dataset: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(
            "The crop dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    for column in ("rainfall_mm", "fertilizer_kg", "yield_qtl"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    return data


def build_advisory(farm, crop_season_average, language):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is not set. Add it to your environment or .env file "
            "to generate an advisory."
        )

    client = Groq(api_key=api_key)
    farm_facts = {
        "farm_id": str(farm["farm_id"]),
        "district": str(farm["district"]),
        "crop": str(farm["crop"]),
        "season": str(farm["season"]),
        "yield_qtl": float(farm["yield_qtl"]),
        "crop_season_average_yield_qtl": round(float(crop_season_average), 2),
        "rainfall_mm": (
            float(farm["rainfall_mm"])
            if pd.notna(farm["rainfall_mm"])
            else None
        ),
        "fertilizer_kg": (
            float(farm["fertilizer_kg"])
            if pd.notna(farm["fertilizer_kg"])
            else None
        ),
    }

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful agricultural extension assistant. Use only "
                    "the supplied facts. Do not claim to know the cause of low "
                    "yield; distinguish observations from possibilities and ask "
                    "the farmer questions before recommending a diagnosis. Give "
                    "practical, low-risk next steps and advise consulting a local "
                    "agriculture officer before changing inputs. Respond with "
                    "valid JSON only, using exactly these keys: "
                    '"advisory_english" (a short, plain-language advisory), '
                    '"advisory_translation" (the same advisory translated '
                    f"naturally into {language}), and "
                    '"farmer_questions" (an array of 4 to 6 concise questions in English).'
                ),
            },
            {
                "role": "user",
                "content": (
                    "Prepare an advisory for this farm. Mention how its yield "
                    "compares with the crop-and-season average, but do not infer "
                    "causation from the data.\n\n"
                    + json.dumps(farm_facts, ensure_ascii=False, indent=2)
                ),
            },
        ],
        temperature=0.3,
    )

    content = response.choices[0].message.content
    if not content:
        raise ValueError("The AI returned an empty advisory. Please try again.")

    result = json.loads(content)
    required_result_keys = {
        "advisory_english",
        "advisory_translation",
        "farmer_questions",
    }
    if not isinstance(result, dict) or not required_result_keys.issubset(result):
        raise ValueError("The AI response did not contain all required advisory fields.")
    if not isinstance(result["farmer_questions"], list):
        raise ValueError("The AI response contained an invalid farmer-question list.")

    return result


st.title("🌱 Crop Yield Field Advisor")
st.caption(
    "Explore crop and district yield patterns, identify low-yield farms, and "
    "prepare a farmer-friendly advisory."
)

try:
    df = load_farm_data()
except (FileNotFoundError, pd.errors.ParserError, ValueError) as error:
    st.error(f"Unable to load the crop dataset: {error}")
    st.stop()

valid_yield_df = df.dropna(subset=["yield_qtl", "crop", "season", "farm_id"]).copy()
if valid_yield_df.empty:
    st.error("The crop dataset has no farms with a usable yield value.")
    st.stop()

crop_options = sorted(valid_yield_df["crop"].dropna().unique())
selected_crop = st.selectbox("Select a crop", crop_options)
crop_rows = valid_yield_df[valid_yield_df["crop"] == selected_crop]
season_options = sorted(crop_rows["season"].dropna().unique())
selected_season = st.selectbox("Select a season", season_options)

selection = valid_yield_df[
    (valid_yield_df["crop"] == selected_crop)
    & (valid_yield_df["season"] == selected_season)
].copy()
if selection.empty:
    st.info("There are no farms for this crop and season.")
    st.stop()

average_yield = selection["yield_qtl"].mean()
low_yield_cutoff = selection["yield_qtl"].quantile(0.25)
low_yield_farms = selection[selection["yield_qtl"] <= low_yield_cutoff].copy()
low_yield_farms = low_yield_farms.sort_values("yield_qtl")

metric_columns = st.columns(3)
metric_columns[0].metric("Farms in selection", len(selection))
metric_columns[1].metric("Average yield", f"{average_yield:.1f} qtl")
metric_columns[2].metric("Low-yield threshold (25th percentile)", f"{low_yield_cutoff:.1f} qtl")
st.caption(
    "Low-yield farms are defined as those at or below the 25th percentile "
    "within the selected crop and season. Dataset yield units are shown as qtl."
)

left_column, right_column = st.columns([1.2, 1])
with left_column:
    st.subheader(f"{selected_crop} district comparison · {selected_season}")
    district_yields = (
        selection.groupby("district", as_index=False)["yield_qtl"]
        .mean()
        .sort_values("yield_qtl", ascending=False)
        .set_index("district")
    )
    st.bar_chart(district_yields, y="yield_qtl", height=330)
    st.caption("Average yield by district for this crop and season only.")

with right_column:
    st.subheader("Low-yield farms")
    display_columns = [
        "farm_id",
        "district",
        "crop",
        "season",
        "yield_qtl",
        "rainfall_mm",
        "fertilizer_kg",
    ]
    st.dataframe(
        low_yield_farms[display_columns].rename(
            columns={
                "farm_id": "Farm",
                "district": "District",
                "crop": "Crop",
                "season": "Season",
                "yield_qtl": "Yield (qtl)",
                "rainfall_mm": "Rainfall (mm)",
                "fertilizer_kg": "Fertilizer (kg)",
            }
        ),
        hide_index=True,
        use_container_width=True,
    )

st.subheader("Prepare an advisory for a selected farm")
farm_ids = low_yield_farms["farm_id"].astype(str).tolist()
selected_farm_id = st.selectbox("Choose a low-yield farm", farm_ids)
selected_language = st.selectbox("Translate the advisory into", list(LANGUAGES))

if st.button("Generate bilingual advisory", type="primary"):
    farm = low_yield_farms[
        low_yield_farms["farm_id"].astype(str) == selected_farm_id
    ].iloc[0]
    with st.spinner("Preparing the advisory and translation..."):
        try:
            advisory = build_advisory(farm, average_yield, LANGUAGES[selected_language])
        except (APIError, json.JSONDecodeError, ValueError) as error:
            st.error(f"Could not generate the advisory: {error}")
        else:
            st.subheader(f"Farm {selected_farm_id} · advisory")
            english_column, translated_column = st.columns(2)
            with english_column:
                st.markdown("#### English")
                st.write(advisory["advisory_english"])
            with translated_column:
                st.markdown(f"#### {selected_language}")
                st.write(advisory["advisory_translation"])

            st.markdown("#### Questions to ask the farmer")
            for question in advisory["farmer_questions"]:
                st.markdown(f"- {question}")
