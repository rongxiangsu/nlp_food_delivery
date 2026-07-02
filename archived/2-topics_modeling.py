import pandas as pd
import matplotlib.pyplot as plt
import re
import glob
import geopandas as gpd
import ast
import json
import torch
from tqdm import tqdm
import textwrap
from wordcloud import WordCloud
from wordcloud import STOPWORDS
from transformers import AutoTokenizer
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
from bertopic.vectorizers import ClassTfidfTransformer
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance, OpenAI, PartOfSpeech
import openai
from openai import OpenAI

plt.rcParams.update(
    {'font.size': 13, 'font.family': "serif", 'mathtext.fontset': 'dejavuserif', 'xtick.direction': 'in',
     'xtick.major.size': 0.5, 'grid.linestyle': "--", 'axes.grid': True, "grid.alpha": 1, "grid.color": "#cccccc",
     'xtick.minor.size': 1.5, 'xtick.minor.width': 0.5, 'xtick.minor.visible': True, 'xtick.top': True,
     'ytick.direction': 'in', 'ytick.major.size': 0.5, 'ytick.minor.size': 1.5, 'ytick.minor.width': 0.5,
     'ytick.minor.visible': True, 'ytick.right': True, 'axes.linewidth': 0.5, 'grid.linewidth': 0.5,
     'lines.linewidth': 1.5, 'legend.frameon': False, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})

openai.api_key = ''
deepseek = ''

############# 1. Read data #############
# read station data
chargers = pd.read_csv(r'D:\Electrification\GMAP\final\all_stations.csv')
chargers = chargers.drop_duplicates(subset=['place_id'], keep='first')
chargers = chargers[chargers['main_category'] == 'Electric vehicle charging station'].reset_index(drop=True)
chargers['coordinates'] = chargers['coordinates'].apply(ast.literal_eval)
charger_ll = chargers['coordinates'].apply(pd.Series)
chargers = pd.concat([chargers, charger_ll], axis=1)
# cities_count = chargers['query'].value_counts().sort_values(ascending=False)

# covert to geopandas
g_pois = gpd.GeoDataFrame(chargers, geometry=gpd.points_from_xy(chargers['longitude'], chargers['latitude']))
g_pois = g_pois.set_crs('EPSG:4326')
poly = pd.read_pickle(r'F:\Research_Old\Hurricane_Helene\Results\poly_cbg_84.pkl')
poly = poly[~poly['GISJOIN'].str[1:3].isin(['02', '15', '60', '66', '69', '72', '78'])].reset_index(drop=True)
SInUS = gpd.sjoin(g_pois, poly, how='inner', op='within').reset_index(drop=True)
SInUS = SInUS[['place_id', 'GEOID']]
g_pois = g_pois.merge(SInUS, on='place_id')
print('# stations: %s' % len(g_pois))
print('# reviews: %s' % g_pois['reviews'].sum())
# pd.DataFrame(docs).to_csv("russia_after_48hrs_text.txt", index=False)

# read all review contents
charger_reviews = pd.read_csv(r'D:\Electrification\GMAP\final\all_reviews.csv')
charger_reviews = charger_reviews.drop_duplicates(subset=['review_id'], keep='first')
charger_reviews = charger_reviews[~charger_reviews['review_text'].isnull()].reset_index(drop=True)
charger_reviews = charger_reviews[charger_reviews['place_id'].isin(set(g_pois['place_id']))].reset_index(drop=True)
docs = charger_reviews['review_text'].to_list()

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
charger_reviews['token_count'] = charger_reviews['review_text'].apply(lambda x: len(tokenizer.tokenize(x)))
print('# tokens: %s' % charger_reviews['token_count'].sum())
print('# reviews: %s' % len(charger_reviews))
charger_reviews.to_csv(r'D:\Electrification\GMAP\final\all_reviews_need.csv', index=False)

# wordcloud
positive_tweets = charger_reviews['review_text'][charger_reviews["rating"] > 3]
negative_tweets = charger_reviews['review_text'][charger_reviews["rating"] < 3]
stop_words = list(STOPWORDS) + ['charger', 'charge', 'station', 'charging', 'chargers']
fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(12, 4))
positive_wordcloud = WordCloud(max_font_size=50, max_words=100, background_color="white",
                               stopwords=stop_words).generate(str(positive_tweets))
ax[0].set_title("Positive Reviews")
ax[0].imshow(positive_wordcloud, interpolation="bilinear")
# ax[0].axis("off")
negative_wordcloud = WordCloud(max_font_size=50, max_words=100, background_color="white",
                               stopwords=stop_words).generate(str(negative_tweets))
ax[1].set_title("Negative Reviews")
ax[1].imshow(negative_wordcloud, interpolation="bilinear")
# ax[1].axis("off")
plt.tight_layout()

############# 2. Topic modeling #############
topic_nums = []
for n_neighbor in [5, 15, 30, 50]:
    for n_component in [2, 5, 10, 20]:
        for min_dist in [0, 0.25, 0.5, 1]:
            device = 0 if torch.cuda.is_available() else -1
            embedding_model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
            # embedding_model = pipeline("feature-extraction", model="distilbert-base-cased", device=device)
            umap_model = UMAP(n_neighbors=n_neighbor, n_components=n_component, min_dist=min_dist, metric='cosine',
                              low_memory=False, random_state=42)
            vectorizer_model = CountVectorizer(stop_words="english", ngram_range=(1, 2))
            # cluster_model = KMeans(n_clusters=50) #adjust the number of clusters based on the plot above
            hdbscan_model = HDBSCAN(min_cluster_size=50, metric='euclidean')
            ctfidf_model = ClassTfidfTransformer(reduce_frequent_words=True)
            keybert_model = KeyBERTInspired()  # KeyBERT
            representation_model = {"KeyBERT": keybert_model}

            topic_model = BERTopic(
                embedding_model=embedding_model,  # Step 1 - Extract embeddings
                umap_model=umap_model,  # Step 2 - Reduce dimensionality
                hdbscan_model=hdbscan_model,  # Step 3 - Cluster reduced embeddings
                vectorizer_model=vectorizer_model,  # Step 4 - Tokenize topics
                ctfidf_model=ctfidf_model,  # Step 5 - Extract topic words
                representation_model=representation_model,  # Step 6 - (Optional) Fine-tune topic representation
                nr_topics='auto',  # 'auto'
            )

            topics, probs = topic_model.fit_transform(docs)
            representation = topic_model.get_topic_info()
            representation.to_excel(
                r"D:\Electrification\Topic_Model_Results\n_neighbors_%s_n_components_%s_min_dist_%s_topic_representation.xlsx" % (
                    n_neighbor, n_component, min_dist), index=False)
            document_info = topic_model.get_document_info(docs)
            document_info.to_excel(
                r"D:\Electrification\Topic_Model_Results\n_neighbors_%s_n_components_%s_min_dist_%s_document_representation.xlsx" % (
                    n_neighbor, n_component, min_dist), index=False)
            fig = topic_model.visualize_barchart(top_n_topics=50)
            fig.write_html(
                r"D:\Electrification\Topic_Model_Results\n_neighbors_%s_n_components_%s_min_dist_%s_toptopics.html" % (
                    n_neighbor, n_component, min_dist))
            topic_nums.append(
                [n_neighbor, n_component, min_dist, len(representation), list(representation['Count'].head(5))])


# Summary topics using GPT
def summary_topics(keywords, llm_name):
    instruction = (
        "Based on the keywords related to user reviews on electric vehicle charging stations, summarize the top 10 distinct topics that best summarize these keywords. "
        "Each topic name should be no more than three words, followed by a detailed explanation."
        "Returns a json with format like: {topic_name: explanation, ... }."
    )
    content = f"Keywords:\n{keywords}"
    if llm_name == 'openai':
        response = openai.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {"role": "system", "content": "You are an assistant that classifies review topics."},
                {"role": "user", "content": instruction + "\n\n" + content}
            ],
            temperature=0
        )
    elif llm_name == 'deepseek':
        response = deepseek.chat.completions.create(
            model='deepseek-chat',
            messages=[
                {"role": "system", "content": "You are an assistant that classifies review topics."},
                {"role": "user", "content": instruction + "\n\n" + content}
            ],
            temperature=0
        )

    return response.choices[0].message.content


# Test different parameters:
all_rep = glob.glob(r'D:\Electrification\Topic_Model_Results\*_topic_representation.xlsx')
all_topics = pd.DataFrame()
for kk in tqdm(all_rep):
    representations = pd.read_excel(kk)
    if len(representations) > 10:
        res = summary_topics(representations['Representation'].to_list(), llm_name='openai')
        dict_obj = json.loads(re.search(r'(\{.*\})', res, flags=re.DOTALL).group(1))
        dict_obj = (pd.DataFrame([dict_obj]).T).reset_index()
        dict_obj.columns = ['name', 'description']
        dict_obj['index'] = kk
        all_topics = pd.concat([all_topics, dict_obj])
all_topics.to_csv(r'D:\Electrification\results\all_topics.csv')
