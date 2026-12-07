import pandas as pd

# For converting data
from ast import literal_eval
import numpy as np

# For count matrix and cosine similarity
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# import databases
metadata = pd.read_csv('../movies_metadata.csv', low_memory=False)
credits = pd.read_csv('../credits.csv', low_memory=False)
keywords = pd.read_csv('../keywords.csv', low_memory=False)

# remove rows with bad IDs
metadata = metadata.drop([19730, 29503, 35587])

# Convert IDs to int.
keywords['id'] = keywords['id'].astype('int')
credits['id'] = credits['id'].astype('int')
metadata['id'] = metadata['id'].astype('int')

# Merge keywords and credits into the main metadata
metadata = metadata.merge(credits, on='id')
metadata = metadata.merge(keywords, on='id')

print(metadata.head(2))

features = ['cast', 'crew', 'keywords', 'genres']
for feature in features:
    metadata[feature] = metadata[feature].apply(literal_eval)

def get_director(x):
    for i in x:
        if i['job'] == 'Director':
            return i['name']
    return np.nan

def get_list(x):
    if isinstance(x, list):
        names = [i['name'] for i in x]
        # Only return the first 3 if the list is longer
        if len(names) > 3:
            names = names[:3]
        return names
    # In case of missing/malformed data
    return []

metadata['director'] = metadata['crew'].apply(get_director)
features = ['cast', 'keywords', 'genres']
for feature in features:
    metadata[feature] = metadata[feature].apply(get_list)

print(metadata[['title', 'cast', 'director', 'keywords', 'genres']].head(3))

# Convert to lower_string and remove the space from names
def clean_data(x):
    if isinstance(x, list):
        return [str.lower(i.replace(" ", "")) for i in x]
    else:
        # Check if director exists. If not, return empty string
        if isinstance(x, str):
            return str.lower(x.replace(" ", ""))
        else:
            return ''

# Apply clean_data function to your features.
features = ['cast', 'keywords', 'director', 'genres']

for feature in features:
    metadata[feature] = metadata[feature].apply(clean_data)

def create_word_soup(x):
    return ' '.join(x['keywords']) + ' ' + ' '.join(x['cast']) + ' ' + x['director'] + ' ' + ' '.join(x['genres'])

metadata['soup']= metadata.apply(create_word_soup, axis = 1)

print(metadata[['soup']].head(2))

# Create the count matrix
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(metadata['soup'])
print(count_matrix.shape)

# Construct a reverse map of indices and movie titles
indices = pd.Series(metadata.index, index=metadata['title']).drop_duplicates()

# Because of space constrains we're building the cosine_similarity for ONE movie at the time
#cosine_sim2 = cosine_similarity(count_matrix, count_matrix)
def get_recommendations(title):
    # Get the movie index
    idx = indices[title]
    
    # Calculate the cosine similarity for this particular movie
    cosine_sim = cosine_similarity(count_matrix[idx], count_matrix).flatten()

    # Get the pairwise similarity scores of all movies with that movie
    sim_scores = list(enumerate(cosine_sim))

    # Sort the movies so top ones are first
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get the scores of top 10 most similar
    sim_scores = sim_scores[1:11]

    # Get the movies indices
    movie_indices = [i[0] for i in sim_scores]

    # Return top 10 most similar movies
    return metadata['title'].iloc[movie_indices]

# Program simple interface:
movie = input('Write a movie title you want to get a recommendation on: ')
print("The movies we recommend are: ")
print(get_recommendations(movie))