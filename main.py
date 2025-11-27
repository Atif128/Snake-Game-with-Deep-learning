from game import *
from training_data import generate_training_data
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from plotting import plot_game_scores, plot_training_history

white = (255,255,255)
black = (0,0,0)
red = (255,80,80)
green = (0,255,128)
display_width = 500
display_height = 500

pygame.init()
display=pygame.display.set_mode((display_width,display_height))
clock=pygame.time.Clock()

'''
LEFT -> button_direction = 0
RIGHT -> button_direction = 1
DOWN ->button_direction = 2
UP -> button_direction = 3
'''
training_data_x, training_data_y, scores = generate_training_data(display,clock)

# Plot game scores
plot_game_scores(scores)

model = Sequential()
model.add(Dense(units=9,input_dim=7))

model.add(Dense(units=15, activation='relu'))
model.add(Dense(units=3,  activation = 'softmax'))

model.compile(loss='mean_squared_error', optimizer='adam', metrics=['accuracy'])
history = model.fit((np.array(training_data_x).reshape(-1,7)),( np.array(training_data_y).reshape(-1,3)), batch_size = 256,epochs= 3)

# Plot training history
plot_training_history(history)

model.save_weights('model.weights.h5')
model_json = model.to_json()
with open('model.json', 'w') as json_file:
    json_file.write(model_json)