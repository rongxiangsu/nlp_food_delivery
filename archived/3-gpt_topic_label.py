import pandas as pd
import re
import os
import ast
import json
from tqdm import tqdm
import openai
from openai import OpenAI

# openai.api_key = ''
openai.api_key = ''
# deepseek = ''
deepseek = ''


############# Assign a topic and score to each review based on GPT #############
def classify_review(review_text, topics, llm_name):
    instruction = (
        "Given the predefined list of topics and their descriptions, identify which topics are mentioned in the review. A review may cover one or multiple topics. "
        "For each identified topic, assign a sentiment rating from 1 to 5 (1 = very negative, 5 = very positive). "
        "Return only a JSON object with topic names as keys and star ratings as values. If no relevant topics are found, return NA."
    )
    messages = [
        {"role": "system", "content": "You are an assistant that classifies review topics and sentiments."},
        {"role": "user", "content": instruction + "\n\nTopics: " + json.dumps(topics) + "\nReview:\n" + review_text}
    ]
    if llm_name == 'openai':
        response = openai.chat.completions.create(
            model='gpt-4o-mini',
            messages=[{"role": "system", "content": "You are an assistant that classifies review topics."},
                      {"role": "user",
                       "content": instruction + "\n\nTopics: " + json.dumps(topics) + "\nReview:\n" + review_text}],
            temperature=0)
    elif llm_name == 'deepseek':
        response = deepseek.chat.completions.create(
            model='deepseek-chat',
            messages=[{"role": "system", "content": "You are an assistant that classifies review topics."},
                      {"role": "user",
                       "content": instruction + "\n\nTopics: " + json.dumps(topics) + "\nReview:\n" + review_text}],
            temperature=0)
    return response.choices[0].message.content


topics = {"Charger Reliability": "Whether chargers are functioning or stations are open",
          "Location Accessibility": "Ease of finding stations and proximity to other amenities",
          "Cost & Pricing": "Perceived affordability or expense of charging",
          "Parking Availability": "Availability and adequacy of parking spaces at stations",
          "Connector Compatibility": "Support for various EV models and plug types",
          "Ease of Use/Pay": "User-friendliness of charging systems and payment process",
          "Cleanliness & Safety": "Cleanliness, safety, lighting, restrooms, litter, and additional amenities",
          "Charging Speed": "Time required to charge, especially fast charging",
          "Service Quality": "Staff support and customer service experience",
          "Crowding & Wait": "Station busyness and wait times", }
charger_reviews = pd.read_csv(r'D:\Electrification\GMAP\final\all_reviews_need.csv', index_col=0)
charger_reviews = charger_reviews[charger_reviews['token_count'] > 1].reset_index(drop=True)
print('total input token: %s' % (76 * len(charger_reviews) + sum(charger_reviews['token_count'])))
print('total output token: %s' % (100 * len(charger_reviews)))
print('total seconds: %s hours' % (8 * len(charger_reviews) / 3600))
path_l = r'D:\Electrification\results\labels_full'
exist_files = os.listdir(path_l)
for kk in tqdm(range(90000, 100000)):
    review_id = charger_reviews.loc[kk, 'review_id']
    contains_keyword = any(review_id in name for name in exist_files)
    if not contains_keyword:
        # deepseek
        result_ds = classify_review(charger_reviews['review_text'][kk], topics, 'deepseek')
        try:
            try:
                result_ds = json.loads(re.search(r'(\{.*\})', result_ds, flags=re.DOTALL).group(1))
            except:
                result_ds = ast.literal_eval(re.search(r'(\{.*\})', result_ds, flags=re.DOTALL).group(1))
        except:
            result_ds = {}
        result_ds['review_id'] = review_id
        with open(r"%s\%s_deepseek_%s.json" % (path_l, kk, review_id), "w") as f:
            json.dump(result_ds, f, indent=4)

        # gpt
        result_gpt = classify_review(charger_reviews['review_text'][kk], topics, 'openai')
        try:
            try:
                result_gpt = json.loads(re.search(r'(\{.*\})', result_gpt, flags=re.DOTALL).group(1))
            except:
                result_gpt = ast.literal_eval(re.search(r'(\{.*\})', result_gpt, flags=re.DOTALL).group(1))
        except:
            result_gpt = {}
        result_gpt['review_id'] = review_id
        with open(r"%s\%s_gpt_%s.json" % (path_l, kk, review_id), "w") as f:
            json.dump(result_gpt, f, indent=4)
