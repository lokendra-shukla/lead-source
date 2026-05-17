# Lead Quality Dashboard

Python, Streamlit dashboard **"Lead Quality Dashboard"**. The app helps a account manager decide which lead sources to **Scale**, **Optimize**, **Watchlist**, or **Pause** based on CSV validation, carrier acceptance, phone validity, geography quality, form completion behavior, and volume confidence.

---

## Project Objective

The dashboard turns a raw lead CSV into an account-management decision console. It answers:

- Which sources should we scale?
- Which sources create operational waste?
- Where are we losing lead quality by state or pincode?
- Are completion-time patterns suspicious or operationally inefficient?

The app is designed to keep source-level recommendations. If the uploaded CSV does not contain a source-like column, the dashboard still shows validation, geography, and time/completion analysis, but it does **not** invent fake source recommendations.
