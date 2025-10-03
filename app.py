
# from flask import Flask, jsonify
# from flask_cors import CORS
# import pickle

# app = Flask(__name__)
# CORS(app)  # Allow frontend to fetch

# # Load toplist.pkl
# with open('toplist.pkl', 'rb') as f:
#     toplist = pickle.load(f)

# # Convert to list of dicts
# try:
#     data_list = toplist[['Image-URL-M', 'Book-Author', 'Book-Title', 'avg_ratings', 'num_ratings']].to_dict(orient='records')
# except Exception:
#     # Fallback if toplist is not a DataFrame
#     data_list = [dict(item) for item in toplist]

# @app.route('/toplist')
# def get_toplist():
#     return jsonify(data_list)

# if __name__ == '__main__':
#     app.run(debug=True)
from flask import Flask, jsonify, request
from flask_cors import CORS
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load toplist
with open('toplist.pkl', 'rb') as f:
    toplist = pickle.load(f)

# Load recommendation data
with open('pt.pkl', 'rb') as f:
    pt = pickle.load(f)

with open('similarity_score.pkl', 'rb') as f:
    similarity_score = pickle.load(f)

with open('books_df.pkl', 'rb') as f:
    books_df = pickle.load(f)

# Convert toplist to dict
try:
    data_list = toplist[['Image-URL-M', 'Book-Author', 'Book-Title', 'avg_ratings', 'num_ratings']].to_dict(orient='records')
except Exception:
    data_list = [dict(item) for item in toplist]

@app.route('/toplist')
def get_toplist():
    return jsonify(data_list)

# Recommendation endpoint
@app.route('/recommend', methods=['POST'])
def recommend_book():
    data = request.get_json()
    book_name = data.get('book_name')
    if not book_name:
        return jsonify({'error': 'Book name required'}), 400

    matches = np.where(pt.index == book_name)[0]
    if len(matches) == 0:
        return jsonify({'error': f"'{book_name}' not found"}), 404

    index = matches[0]
    similar_items = sorted(
        list(enumerate(similarity_score[index])),
        key=lambda x: x[1],
        reverse=True
    )[1:6]  # top 5 similar books

    recommendations = []
    for i in similar_items:
        temp_df = books_df[books_df['Book-Title'] == pt.index[i[0]]]
        temp_df = temp_df.drop_duplicates(subset='Book-Title')
        item = [
            temp_df['Book-Title'].values[0],
            temp_df['Book-Author'].values[0],
            temp_df['Image-URL-M'].values[0]
        ]
        recommendations.append(item)

    return jsonify(recommendations)

if __name__ == '__main__':
    app.run(debug=True)
