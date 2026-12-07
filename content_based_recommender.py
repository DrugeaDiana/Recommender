import pandas as pd
# import vectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Function to get recommendation based on a title
def get_recommendations(title):
    # Get the movie index
    idx = indices[title]
    
    # Calculate the cosine similarity for this particular movie
    cosine_sim = linear_kernel(tfidf_matrix[idx], tfidf_matrix).flatten()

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


# Working on the databse:

# Importing database
metadata = pd.read_csv('../movies_metadata.csv', low_memory=False)

# Creating a Term Frequency-Inverse Document Frequency vector for each entry, where each column = a word, each row = movie

# Define a TF-ID object, remove english stop words
tfidf = TfidfVectorizer(stop_words='english')

# Replace NaN with empty strings
metadata['overview'] = metadata['overview'].fillna('')

# The required TF-ID matrix
tfidf_matrix = tfidf.fit_transform(metadata["overview"])

# for the next part, calculating the cosine similarities to calculate a numeric quantity that denotes the similarity between two movies
# each movie will be a 1x45466 column vector where each column will be a similarity score with each movie
# BECAUSE of memory size constraints, we will calculate for each movie whenever we make the recommendation, instead of computing for every movie once

# Construct a reverse map of indices and movie titles
indices = pd.Series(metadata.index, index=metadata['title']).drop_duplicates()

# Program simple interface:
movie = input('Write a movie title you want to get a recommendation on: ')
print("The movies we recommend are: ")
print(get_recommendations(movie))