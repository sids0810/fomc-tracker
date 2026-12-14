import requests
from bs4 import BeautifulSoup
import pandas as pd
import re
from urllib.parse import urljoin
from utils import DATA_DIR, CLEAN_DIR, RAW_DIR, normalize_text
import time
from datetime import datetime

STATEMENT_TITLE = "Federal Reserve issues FOMC statement"
FED_URL = "https://www.federalreserve.gov/"
FED_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"



def get_title(raw_html):
    soup = BeautifulSoup(raw_html, 'html.parser')
    main_content = soup.find('div', id='article')
    title = main_content.find('h3', {'class': 'title'})
    return title.get_text(strip=True)

def fetch(url):
    response = requests.get(url, timeout = 10)
    response.raise_for_status()
    return response.content

def extract_statements(raw_html):
    soup = BeautifulSoup(raw_html, 'html.parser')
    main_content = soup.find('div', id='article')
    paragraphs = main_content.find_all('p')
    cleaned_paragraphs = []
    title = get_title(raw_html)
    for p in paragraphs:
        if p.has_attr('class'):
            continue
        if title == STATEMENT_TITLE and p.find('a'):
            continue
        clean_p = normalize_text(p.get_text(separator=' '))
        if clean_p:
            cleaned_paragraphs.append(clean_p)
    clean_text = "\n\n".join(cleaned_paragraphs)
    return clean_text, title

def clean_all():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for file in sorted(RAW_DIR.glob("*.html")):
        clean_text, title = extract_statements(file.read_text(encoding="utf-8"))
        if clean_text != "":
            date_string = file.stem
            file_path = CLEAN_DIR / f"{date_string}.txt"
            is_statement = (title == STATEMENT_TITLE)
            print(f"Cleaning: {file.name} -> Saving to {file_path.name} | is_statement: {is_statement}")
            file_path.write_text(clean_text, encoding="utf-8")
            rows.append({"date":date_string, "title":title, "is_statement":is_statement, "n_chars":len(clean_text)})
        else:
            print(f"No text extracted! Check raw file: {file.name}")
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "index.csv", index=False)

def fetch_urls():
    link_pattern = re.compile(r"/newsevents/pressreleases/monetary\d{8}a\.htm")
    statement_links = []
    soup = BeautifulSoup(fetch(FED_CALENDAR_URL), 'html.parser')
    for a_tag in soup.find_all("a", href=link_pattern):
        scraped_href = a_tag["href"]
        absolute_href = urljoin(FED_URL, scraped_href)
        statement_links.append(absolute_href)
    statement_links = list(set(statement_links))
    statement_links.sort()
    return statement_links

def download_statements(scraped_urls):
    output_folder = RAW_DIR
    output_folder.mkdir(parents=True, exist_ok=True)

    for url in scraped_urls:
        date_string = re.search(r"monetary(\d{8})a\.htm", url).group(1)
        date_object = datetime.strptime(date_string, "%Y%m%d")
        date_string = date_object.strftime("%Y-%m-%d")
        file_path = output_folder / f"{date_string}.html"
        if file_path.exists():
            print(f"Skipping {file_path.name} (Cache Found)")
            continue
        print(f"Downloading: {url} -> Saving to {file_path.name}")
        html = fetch(url)
        file_path.write_bytes(html)
        time.sleep(1)

if __name__ == "__main__":
    scraped_urls = fetch_urls()
    download_statements(scraped_urls)
    clean_all()
    