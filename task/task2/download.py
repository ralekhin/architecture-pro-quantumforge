import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

URLS = [
    'https://starwars.fandom.com/wiki/Darth_Vader',
    'https://starwars.fandom.com/wiki/Luke_Skywalker',
    'https://starwars.fandom.com/wiki/Anakin_Skywalker',
    'https://starwars.fandom.com/wiki/Palpatine',
    'https://starwars.fandom.com/wiki/Obi-Wan_Kenobi',
    'https://starwars.fandom.com/wiki/Yoda',
    'https://starwars.fandom.com/wiki/Han_Solo',
    'https://starwars.fandom.com/wiki/Chewbacca',
    'https://starwars.fandom.com/wiki/Leia_Organa',
    'https://starwars.fandom.com/wiki/Mace_Windu',
    'https://starwars.fandom.com/wiki/Qui-Gon_Jinn',
    'https://starwars.fandom.com/wiki/Darth_Maul',
    'https://starwars.fandom.com/wiki/Tatooine',
    'https://starwars.fandom.com/wiki/Alderaan',
    'https://starwars.fandom.com/wiki/Coruscant',
    'https://starwars.fandom.com/wiki/Naboo',
    'https://starwars.fandom.com/wiki/Mustafar',
    'https://starwars.fandom.com/wiki/Hoth',
    'https://starwars.fandom.com/wiki/Endor',
    'https://starwars.fandom.com/wiki/Lightsaber',
    'https://starwars.fandom.com/wiki/Death_Star',
    'https://starwars.fandom.com/wiki/Millennium_Falcon',
    'https://starwars.fandom.com/wiki/TIE_fighter',
    'https://starwars.fandom.com/wiki/X-wing_fighter',
    'https://starwars.fandom.com/wiki/Star_Destroyer',
    'https://starwars.fandom.com/wiki/Jedi',
    'https://starwars.fandom.com/wiki/Sith',
    'https://starwars.fandom.com/wiki/Clone_troopers',
    'https://starwars.fandom.com/wiki/Stormtrooper',
    'https://starwars.fandom.com/wiki/Galactic_Empire',
    'https://starwars.fandom.com/wiki/Rebel_Alliance',
    'https://starwars.fandom.com/wiki/Clone_Wars',
    'https://starwars.fandom.com/wiki/Galactic_Civil_War',
    'https://starwars.fandom.com/wiki/Jedi_Order',
    'https://starwars.fandom.com/wiki/The_Force',
]

OUTPUT_DIR = "raw_base"
DELAY_RANGE = (3, 6)
# docker run -d --name flaresolverr -p 8191:8191 flaresolverr/flaresolverr:latest
FLARESOLVERR_URL = "http://localhost:8191/v1"


def get_via_flaresolverr(url):
    """Отправляет запрос через FlareSolverr"""
    payload = {
        "cmd": "request.get",
        "url": url,
        "maxTimeout": 60000,
        "session": "fandom-session"
    }

    try:
        resp = requests.post(FLARESOLVERR_URL, json=payload, timeout=90)
        data = resp.json()

        if data.get("solution", {}).get("status") == 200:
            return data["solution"]["response"]
        else:
            print(f"Ошибка FlareSolverr: {data}")
            return None
    except Exception as e:
        print(f"Ошибка соединения с FlareSolverr: {e}")
        return None


def get_clean_text_from_url(url):
    """Загружает страницу и извлекает основной текст"""
    try:
        resp = get_via_flaresolverr(url)
    except Exception as e:
        print(f"Ошибка загрузки {url}: {e}")
        return None

    soup = BeautifulSoup(resp, "lxml")
    article = soup.find("article") or soup.find("div", class_="mw-parser-output") or soup.body
    if not article:
        return None

    for tag in article.find_all(["script", "style", "nav", "footer", "aside", "header"]):
        tag.decompose()

    lines = []
    for elem in article.find_all(["p", "h1", "h2", "h3", "li"]):
        text = elem.get_text(strip=True)
        if text and len(text) > 20:
            lines.append(text)

    return "\n".join(lines)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for i, url in enumerate(URLS, 1):
        print(f"[{i}/{len(URLS)}] Обработка: {url}")

        path = urlparse(url).path
        filename = path.strip("/").replace("wiki/", "").replace("/", "_")
        if not filename:
            filename = f"page_{i}"
        filename += ".txt"
        filepath = os.path.join(OUTPUT_DIR, filename)

        if os.path.exists(filepath):
            print(f"  Файл {filename} уже есть, пропускаем")
            continue

        text = get_clean_text_from_url(url)
        if text:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"  Сохранено: {filename} ({len(text)} символов)")
        else:
            print(f"  Не удалось получить текст")


if __name__ == "__main__":
    main()