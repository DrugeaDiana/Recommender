# Recommender

## Simple_recommender

Based on the votes received by movies and how many of them they've got, it creates a list of top 10 movies. It uses the weighted rating formula that IMDB uses as well.
For that, it calculates the number of votes per movie, the minimum amount of votes to be taken in consideration, the average rating and the mean vote.
For this program, the "cut-off" has been that the movies has more votes than 90% of the movies in the list.

## Content_Based_Recommender

Based on plot descriptions of each movie, a list of movies is given as recommendations.
For this, we compute a Term Frequency-Inverse Document Frequency, so we can have the frequency of a word occuring in a description, down-weighted by the number of descriptions in which it occurs. In this part, I've used the built-in ``TfIdfVectorizer`` class from ``scikit-learn``

Afterwards I've calculated the cosine similarity to calculate a numeric quantity that denotes the similarity between two movies. Because of using the TD-IDF vectorizer, I've calculated the dot product between each vector, by using ``linear_kernel()`` from ``sklearn``, which gives a faster result for the same thing.

Because the database is huge, instead of calculating the cosine similarity for each movie regarding *every* movie, I've instead reduced to calculating it *just* for the movie we want the recommendation for, thus not encountering storage problems. 

## Credits_Genres_Keywords_Based_Recommender

Applying a similar idea from the content_based recommender, I've built one that takes in consideration parts of the credits, genres and keywords of the movie. While calculating the similarities between movies follows the same structure of calculating the cosine similarity between movies, getting the data in a state in which I could work with it was the challenge for this.

First, I've merged the ``keywords`` and ``credits`` databases with the ``metadata`` one based on ``id``, then parsed the data so I have only the first 3 of each, then I've converted the names into one string (eliminating the space between names so "John Michael" is seen as different from "John Adamns"). Then, I've thrown all these 3 categories into a big string, which is then used to calculate the cosine similarity. Just as before, I only calculate the similarity for one movie with *every* other movie at a time.

## User_Based_Recommender

For this, I've split the ratings database into two smaller ones: one that keeps the ratings higher than 2.5 and the other one that keeps the ratings under 2.5. For this, I have assumed that a user likes a movie if it gives a score of 2.5+ out of 5 and the opposite if the score is lower.
Then, I've grouped the databases based on the ``userId``, getting a list of what movies the user had rated.
Based on that, I've calculated its similarity with other users liked movies, applying once again the ``cosine_similarity`` to get a list of 10 users with similar tastes. Then, using the list of movies the user likes and hates, I've went through each selected user and removed the movies already seen and the ones I already know they've watched and disliked. In the end, I've removed the duplicates from the list and displayed the first 10 entries of it.