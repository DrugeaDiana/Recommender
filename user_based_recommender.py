import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# import databases
metadata = pd.read_csv('../movies_metadata.csv', low_memory=False)
ratings = pd.read_csv('../ratings_small.csv', low_memory=False)

print(ratings.head(4))

# remove rows with bad IDs
metadata = metadata.drop([19730, 29503, 35587])

# First going to sort movies into 2 databases: one where the users gave them a bad rating, and one where the users gave them good rating
good_ratings = ratings.copy().loc[ratings["rating"] > 2.5]
bad_ratings = ratings.copy().loc[ratings["rating"] <= 2.5]

# Group the ratings by userId
good_ratings['movieId'] = good_ratings['movieId'].astype('str')
good_ratings = good_ratings.groupby(['userId'])['movieId'].apply(', '.join).reset_index()
bad_ratings['movieId'] = bad_ratings['movieId'].astype('str')
bad_ratings = bad_ratings.groupby(['userId'])['movieId'].apply(', '.join).reset_index()

# Create Count Vectorizer for movieIds
count = CountVectorizer(stop_words='english')
count_matrix = count.fit_transform(good_ratings['movieId'])

def get_similar_user(user_id):
    # Calculate the cosine similarity for this particular user
    cosine_sim = cosine_similarity(count_matrix[user_id], count_matrix).flatten()

    # Get the pairwise similarity scores of all users with that user
    sim_scores = list(enumerate(cosine_sim))

    # Sort the movies so top ones are first
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get the scores of top 10 most similar
    sim_scores = sim_scores[1:11]

    # Get the movies indices
    user_indices = [i[0] for i in sim_scores]

    # Return top 10 most similar movies
    return user_indices

def get_movies_unseen(user_id, similar_users):
    movies_seen = good_ratings['movieId'].iloc[user_id]
    movies_seen = set(map(int, movies_seen.split(",")))

    movies_hated = bad_ratings['movieId'].iloc[user_id]
    movies_hated = set(map(int, movies_hated.split(",")))

    recommendations = []

    for user in similar_users:
        recommended_movies = set(map(int, good_ratings['movieId'].iloc[user].split(",")))
        recommended_movies = (recommended_movies - movies_seen) - movies_hated
        recommendations += recommended_movies

    recommendations = list(set(recommendations))
    return recommendations[1:11]

user_id = input('What is your user_id?: ')

similar = (get_similar_user(user_id))
recommended_for_user = (get_movies_unseen(user_id, similar))
print("Based on your likes, we recommend: " + metadata['title'].iloc[recommended_for_user])