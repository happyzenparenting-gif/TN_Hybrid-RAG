import requests
from bs4 import BeautifulSoup
from pathlib import Path
from collections import Counter
import re

URL = "https://agritech.tnau.ac.in/expert_system/paddy/Schemes.html"
OUTPUT = Path("data/paddy_schemes.md")

DEBUG = True


# 1. Fetch website
def scrape_website():

    response = requests.get(
        URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30
    )

    response.raise_for_status()

    print("HTTP Status:", response.status_code)
    print("HTML characters:", len(response.text))

    return BeautifulSoup(response.content, "html.parser")


# 2. Inspect website structure
def inspect_structure(soup):

    print("\n--- HTML STRUCTURE ---")

    tags = Counter(tag.name for tag in soup.find_all())
    print("Tag counts:", tags)

    keywords = [
        "Tamil Nadu",
        "Kerala",
        "Karnataka",
        "Central Schemes",
        "Seed Multiplication"
    ]

    for keyword in keywords:

        print(f"\nSECTION: {keyword}")

        matches = soup.find_all(
            string=lambda t: t and keyword.lower() in t.lower()
        )

        for match in matches[:3]:

            tag = match.parent

            print("Text:", str(match).strip()[:150])

            for parent in [tag, *list(tag.parents)[:3]]:

                print(
                    "Tag:", parent.name,
                    "| ID:", parent.get("id"),
                    "| Class:", parent.get("class"),
                    "| Name:", parent.get("name")
                )


# 3. Extract and clean content
def clean_content(soup):

    for tag in soup([
        "script", "style", "noscript",
        "nav", "footer", "head"
    ]):
        tag.decompose()

    # Includes content inside nested tables
    raw_text = soup.get_text(separator="\n", strip=True)

    lines = []

    for line in raw_text.splitlines():

        line = " ".join(line.split())

        if not line:
            continue

        if line.lower() in [
            "home", "about us", "contact us",
            "top", "|", "||", "back"
        ]:
            continue

        if "copyright" in line.lower():
            continue

        if line.lower().startswith("home |"):
            continue

        lines.append(line)

    return lines


# 4. Identify relevant scheme sections
def extract_schemes(lines):

    sections = {
        "Tamil Nadu": [],
        "Central Schemes": []
    }

    active_section = None

    for line in lines:

        normalized = re.sub(
            r"[^a-z0-9 ]", "", line.lower()
        ).strip()

        # Identify section headings
        if normalized in ["tamil nadu", "tamilnadu"]:
            active_section = "Tamil Nadu"
            continue

        elif normalized in [
            "kerala", "karnataka",
            "state level schemes"
        ]:
            active_section = None
            continue

        elif normalized in [
            "central schemes",
            "central level schemes"
        ]:
            active_section = "Central Schemes"
            continue

        if active_section:
            sections[active_section].append(line)

    markdown = [
        "# Tamil Nadu Paddy Schemes",
        "",
        f"Source: {URL}",
        ""
    ]

    extracted_count = 0

    for section, content in sections.items():

        print(f"{section}: {len(content)} lines")

        if content:

            markdown.append(f"## {section}")
            markdown.append("")
            markdown.extend(content)
            markdown.append("")

            extracted_count += len(" ".join(content))

    # Fallback if headings differ from expected structure
    if extracted_count < 3000:

        print(
            "\nWARNING: Section detection incomplete."
            "\nSaving full cleaned content for inspection."
        )

        markdown = [
            "# Paddy Schemes - Full Source",
            "",
            f"Source: {URL}",
            "",
            "> Section filtering requires validation.",
            ""
        ] + lines

    return "\n".join(markdown)


# 5. Validate and save Markdown
def save_markdown(content):

    if len(content) < 3000:
        raise ValueError(
            "Insufficient scheme content extracted."
        )

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT.write_text(
        content,
        encoding="utf-8"
    )

    print("\n--- SUCCESS ---")
    print("File saved:", OUTPUT)
    print("Total characters:", len(content))
    print("Total words:", len(content.split()))

    print("\n--- CONTENT PREVIEW ---\n")
    print(content[:2500])


# 6. Execute pipeline
if __name__ == "__main__":

    soup = scrape_website()

    if DEBUG:
        inspect_structure(soup)

    lines = clean_content(soup)

    content = extract_schemes(lines)

    save_markdown(content)
