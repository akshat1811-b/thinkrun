import easyocr
import re
from collections import Counter
from database.sku_codes import sku_codes

reader = easyocr.Reader(['en'])
results = reader.readtext("images/c1_2.JPG")

inventory = Counter()

sku_found = False

# First pass: Look for SKU
for detection in results:
    text = detection[1].upper()

    if re.fullmatch(r"\d{6}", text):
        if text in sku_codes:
            inventory[sku_codes[text]] += 1
            sku_found = True

    if "AQUARIUS" in text:
        inventory["Aquarius"] += 1
        # break

    elif "PLUS" in text:
        inventory["Coca Cola Plus"] += 1
        # break


print("\nFinal Inventory:\n")

for product, count in inventory.items():
    print(f"{product}: {count}")