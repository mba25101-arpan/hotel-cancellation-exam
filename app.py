from pathlib import Path
import calendar
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel cancellation dashboard", layout="wide")
root = Path(__file__).resolve().parent
@st.cache_resource
def load_model():
    return joblib.load(root / "hotel.joblib")

bundle = load_model()
st.title("Hotel cancellation dashboard")
summary = pd.read_csv(root / "dashboard.csv")
hotel = st.selectbox("Dashboard hotel", ["All hotels"] + sorted(summary.hotel.unique()))
year = st.selectbox("Arrival year", ["All years"] + sorted(summary.arrival_date_year.unique()))
if hotel != "All hotels":
    summary = summary[summary.hotel == hotel]
if year != "All years":
    summary = summary[summary.arrival_date_year == year]
booked, canceled = summary["size"].sum(), summary["sum"].sum()
a, b, c = st.columns(3)
a.metric("Cleaned historical bookings", f"{booked:,}")
b.metric("Cancellations", f"{canceled:,}")
c.metric("Cancellation rate", f"{canceled / booked:.1%}")
monthly = summary.groupby("arrival_date_month")[["size","sum"]].sum()
rates = (100 * monthly["sum"] / monthly["size"]).reindex(list(calendar.month_name)[1:]).dropna()
st.bar_chart(rates.rename("Cancellation rate (%)"), sort=False)
st.subheader("Score a booking")
st.caption(f"Model: {bundle['name']}. Enter information known when the reservation is made.")
with st.form("booking"):
    cols = st.columns(4)
    record = {}
    for i, (name, values) in enumerate(bundle["inputs"].items()):
        label = name.replace("_"," ").capitalize()
        with cols[i % 4]:
            if isinstance(values,list):
                record[name] = st.selectbox(label,values)
            elif name == "adr":
                record[name] = st.number_input("Quoted daily rate",min_value=0.,value=values["default"])
            else:
                record[name] = st.number_input(label,min_value=int(values["min"]),max_value=int(values["max"]),value=int(values["default"]))
    submitted = st.form_submit_button("Estimate cancellation risk")
if submitted:
    if sum(record[k] for k in ["adults","children","babies"]) == 0:
        st.error("Enter at least one guest.")
    else:
        record["adr"] = min(record["adr"], bundle["inputs"]["adr"]["max"])
        probability = bundle["model"].predict_proba(pd.DataFrame([record]))[0,1]
        st.metric("Estimated cancellation probability", f"{probability:.1%}")
        st.write("Prediction:", "Canceled" if probability >= .5 else "Not canceled")
        st.subheader("Reservation manager recommendation")
        if probability >= .5:
            st.write("Prioritize a courteous reconfirmation and offer date-change options. Keep the room reserved until the guest confirms a change.")
        else:
            st.write("Use the standard confirmation schedule. Track aggregate risk by arrival date to plan staffing and follow-up capacity.")
