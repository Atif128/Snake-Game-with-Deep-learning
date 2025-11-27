import matplotlib.pyplot as plt

def plot_game_scores(scores):
    plt.figure(figsize=(10, 5))
    plt.plot(scores)
    plt.title('Game Scores Over Time')
    plt.xlabel('Game Number')
    plt.ylabel('Score')
    plt.grid(True)
    plt.show()

def plot_training_history(history):
    # Plot training & validation accuracy values
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    if 'accuracy' in history.history:
        plt.plot(history.history['accuracy'])
        plt.title('Model Accuracy')
        plt.ylabel('Accuracy')
        plt.xlabel('Epoch')
        plt.legend(['Train'], loc='upper left')

    # Plot training & validation loss values
    plt.subplot(1, 2, 2)
    if 'loss' in history.history:
        plt.plot(history.history['loss'])
        plt.title('Model Loss')
        plt.ylabel('Loss')
        plt.xlabel('Epoch')
        plt.legend(['Train'], loc='upper left')
        
    plt.show()
