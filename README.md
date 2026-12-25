# Next-hour traffic forecast

Predicts how many vehicles will pass in the next hour on Interstate 94 westbound, between Minneapolis and St Paul. One Streamlit app, no API key and no separate server.

| Method | Average miss on unseen months |
| --- | --- |
| **Gradient boosting (used)** | **147 vehicles per hour** |
| Random forest | 152 |
| Same as last week | 350 |
| Same as the hour before | 586 |

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The trained model and the hourly counts are in the repository, so it works straight away.

## In the app

- **Replay a day:** forecasts next to the real counts, on days the model never saw
- **What if:** make the road busier or quieter and see the next hour change
- **Weekly pattern:** the usual count for every hour of the week
- **How good is it:** the test, the comparison and the limits

## How it was tested

The hours stay in time order: the oldest 70% to learn, the next 10% to choose the model, and the newest 20% (December 2017 to September 2018) for one final score. Hours with a missing earlier count are left out, never filled in.

## Train again

Download the data from [UCI](https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume), then:

```bash
python -m traffic.train --data Metro_Interstate_Traffic_Volume.csv
```

## Put it online

In [Streamlit Community Cloud](https://share.streamlit.io) choose this repository, branch `main`, main file `app.py`, and Python 3.12 under Advanced settings.

## Limits

One road and data from 2012 to 2018. It is not live traffic, looks one hour ahead, and does not know about accidents, roadworks or weather.

Data: John Hogue, *Metro Interstate Traffic Volume*, UCI Machine Learning Repository, CC BY 4.0. Rows were merged to one per hour.
