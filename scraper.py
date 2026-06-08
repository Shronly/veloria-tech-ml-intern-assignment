"""
scraper.py
Veloria Tech ML Intern Assignment — Task 1

Scrapes the last 10 completed India vs Australia ODI matches from HowStat.
Collects: match date, team names, venue, result, top scorer + score.
Output: match_data.csv

Run:
    pip install requests beautifulsoup4 pandas
    python scraper.py
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin
import pandas as pd
import time

BASE_URL = "http://www.howstat.com/cricket/Statistics/Matches/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}


def get_match_list():
    """
    Fetches India vs Australia ODI match list from HowStat (all time, sorted oldest first).
    Returns a list of dicts. We reverse and take the 10 most recent completed matches.
    """
    url = (
        BASE_URL
        + "MatchListCountry_ODI.asp"
        + "?A=IND&B=AUS&C=HOME&Range=1971010120261231&SortOrder=Match"
    )

    print("Fetching India vs Australia ODI match list from HowStat...")
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")
    rows = soup.find_all("tr")

    matches = []
    for row in rows:
        cols = row.find_all("td")
        if len(cols) < 5:
            continue

        # Match rows start with a row number in col[0]
        row_num = cols[0].get_text(strip=True)
        if not row_num.isdigit():
            continue

        date_text = cols[1].get_text(strip=True)
        venue_text = cols[3].get_text(strip=True)
        result_text = cols[4].get_text(strip=True)

        # Only include completed matches (skip No Result / Abandoned)
        if not result_text or "No Result" in result_text or "Abandoned" in result_text:
            continue

        # Extract scorecard link from any column
        scorecard_url = ""
        for col in cols:
            a = col.find("a", href=True)
            if a and "MatchScorecard" in a["href"]:
                href = a["href"]
                print("HREF FOUND:", href)
                if href.startswith("http"):
                    scorecard_url = href
                else:
                    scorecard_url = urljoin(
                        BASE_URL, 
                        href
                    )       
                print("SCORECARD URL:", scorecard_url)
                break

        matches.append({
            "date": date_text,
            "venue": venue_text,
            "result": result_text,
            "scorecard_url": scorecard_url,
        })

    # Reverse to get most recent first, then take 10
    matches.reverse()
    return matches[:100]


def get_top_scorer(scorecard_url):
    """
    Visits a match scorecard page and returns the top scorer (name, runs).
    Parses batting rows looking for the highest individual score across both innings.
"""

    if not scorecard_url:
        return "N/A", "N/A"

    try:
        resp = requests.get(scorecard_url, headers=HEADERS, timeout=15)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        top_score = -1
        top_scorer = ""

        for row in soup.find_all("tr"):
            cols = row.find_all("td")

            if len(cols) < 8:
                continue

            player_name = (
                cols[0]
                .get_text(strip=True)
                .replace("*", "")
                .replace("†", "")
            )
            runs_text = cols[2].get_text(strip=True).replace("*", "")
            

            skip_keywords = [
                "TOTAL",
                "Extras",
                "BATTING",
                "BOWLING",
                "Fall of Wickets",
                "Did Not Bat",
                "MATCH INFORMATION"
            ]

            # Player name should not be extremely long
            if len(player_name) > 50:
                continue

            # Runs must be numeric
            if not runs_text.isdigit():
                continue

            


            if any(keyword in player_name for keyword in skip_keywords):
                continue

            

            if runs_text.isdigit():
                runs = int(runs_text)
            

                if runs > top_score:
                    top_score = runs
                    top_scorer = player_name

        

        return top_scorer, str(top_score)

    except Exception as e:
        print("ERROR:", e)
        return "N/A", "N/A"


def parse_winner(result_text):
    """Extract winning team name from result string like 'India won by 5 wickets'."""
    for team in ["India", "Australia"]:
        if result_text.startswith(team):
            return team
    if " won" in result_text:
        return result_text.split(" won")[0].strip()
    return "Unknown"


def main():
    matches = get_match_list()

    if not matches:
        print("No matches found. Check your internet connection or the HowStat URL.")
        return

    print(f"\nFound {len(matches)} completed matches. Fetching scorecards...\n")

    records = []
    for i, match in enumerate(matches, 1):
        print(f"  [{i}/10] {match['date']} at {match['venue']}")
        top_scorer, top_score = get_top_scorer(match["scorecard_url"])

        records.append({
            "match_date":  match["date"],
            "team_1":      "India",
            "team_2":      "Australia",
            "venue":       match["venue"],
            "result":      match["result"],
            "winner":      parse_winner(match["result"]),
            "top_scorer":  top_scorer,
            "top_score":   top_score,
        })

        time.sleep(1.2)   # Polite delay — don't hammer the server

    df = pd.DataFrame(records)
    output_file = "match_data.csv"
    df.to_csv(output_file, index=False)

    print("\n" + "=" * 60)
    print("SCRAPED DATA")
    print("=" * 60)
    print(df.to_string(index=False))
    print(f"\n✓ Saved to {output_file}")


if __name__ == "__main__":
    main()
