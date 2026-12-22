import numpy as np

def match(taste, movie):
    # taste: how much you like each genre [action, romance, horror, comedy]
    # movie: how much of each genre the movie has
    # return one number: how much you'll enjoy it

    taste = np.array(taste)
    movie = np.array(movie)

    return taste @ movie.T
