from flask import Flask, render_template, request
import pickle
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

movies = pickle.load(open('model/movie_list.pkl', 'rb'))

cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['context'])   # ⚠ DO NOT use .toarray()

def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]

    # Compute similarity only for selected movie
    distances = cosine_similarity(vectors[movie_index], vectors).flatten()

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    for i in movies_list:
        recommended_movies.append(movies.iloc[i[0]].title)

    return recommended_movies
    
    
@app.route('/')
def home():
    movie_list = movies['title'].values
    return render_template('index.html', movies=movie_list)

@app.route('/recommend', methods=['POST'])
def recommend_movie():
    movie = request.form.get('movie')
    recommendations = recommend(movie)
    return render_template(
        'index.html',
        movies=movies['title'].values,
        recommendations=recommendations
    )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)