"""ASSUMED starting point for Part 2. Kept for comparison; do not use.

The brief refers to "this script", but no script was attached. This is a reconstruction of the
usual naive version that shows the failures the brief describes.
"""

import requests
from bs4 import BeautifulSoup
from openai import OpenAI


def summarize(url):
    html = requests.get(url).text                       # 1. no timeout, retry or status check
    text = BeautifulSoup(html, "html.parser").get_text()  # 2. no JavaScript; keeps menus, scripts
    client = OpenAI()
    response = client.chat.completions.create(          # 3. BOTTLENECK: whole page in one prompt
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Summarize this: " + text}],
    )
    return response.choices[0].message.content          # 4. nothing limits the length
