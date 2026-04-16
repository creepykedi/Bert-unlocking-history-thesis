import os
import re
from langdetect import detect
import requests


def get_next_book(number):
    prefix = str(number)[3]
    pp = str(number)[2]
    start = f"https://www.mirrorservice.org/sites/ftp.ibiblio.org/pub/docs/books/gutenberg/1/1/{pp}/{prefix}/{number}/{number}-0.txt"
    return start


def download(url, filename):
    with open(filename, 'wb') as f:
        response = requests.get(url)
        f.write(response.content)
loc = r"C:\Users\Evgeny\Desktop\nova\research paper\datatsets\english\bulk gutenberg"

def load():
    for i in range(11000, 11999):
        url = get_next_book(i)
        download(url, f"{loc}\\{i}.txt")

def filter():
    for i in range(11000, 11999):
        with open(f"{loc}\\{i}.txt", "r", encoding="utf-8") as f:
            text = f.read()
            if text.startswith("<!DOC"):
                try:
                    f.close()
                    os.remove(f"{loc}\\{i}.txt")
                    print(f"Deleted {i}")
                except PermissionError as i:
                    print(f"PermissionError: {i}")

# look first 1000 chars for the year
books_by_year = {}

def find_year():
    year_re = re.compile(r"\b\d{4}\b")
    non_en = 0
    for i in range(11000, 11999):
        try:
            with open(f"{loc}\\{i}.txt", "r", encoding="utf-8") as f:
                text = f.read()
                text = text[:1000]
                # language = detect(text)
                # if language != "en":
                #     non_en += 1
                #     f.close()
                #     os.remove(f"{loc}\\{i}.txt")
                #     continue
                year = year_re.search(text)
                if year:
                    if int(year.group()) < 1000:  # try next value
                        all_years = year_re.findall(text)
                        if all_years:
                            try:
                                year = all_years[1]
                            except IndexError as e:
                                continue
                    year = year.group() if isinstance(year, re.Match) else year
                    if int(year) not in range(1000, 2025):
                        continue
                    books_by_year[i] = year
                #else:
                    #print(text)
                    #print(f"{i}: None")
        except FileNotFoundError as e:
            continue
    print(f"Non-English books: {non_en}")

find_year()
# sort by year
books_by_year = dict(sorted(books_by_year.items(), key=lambda item: item[1]))
print(books_by_year)
print(len(books_by_year))
# group by 50 years period

def group_by_period():
    periods = {}
    for book, year in books_by_year.items():
        if int(year) < 1500:
            span = 100
        elif int(year) > 1850:
            span = 25
        else:
            span = 50
        period = int(year) // span
        period = period * span
        if period not in periods:
            periods[period] = [book]
        else:
            periods[period].append(book)
    return periods

periods = group_by_period()
print(periods)
#save to file json
import json
with open(f"books_by_year.json", "w") as f:
    json.dump(periods, f, indent=4)
