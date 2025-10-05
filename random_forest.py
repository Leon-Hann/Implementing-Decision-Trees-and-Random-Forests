import numpy as np
from decision_tree import DecisionTree
from sklearn.metrics import accuracy_score

class RandomForest:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        criterion: str = "entropy",
        max_features: None | str = "sqrt",
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.criterion = criterion
        self.max_features = max_features

    def get_params(self, deep=True):
        '''
        Returns the parameters from the tree
        '''
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "criterion": self.criterion,
            "max_features": self.max_features
        }
    
    def set_params(self, **params):
        '''
        sets the parameters of the model
        '''
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray):

        self.trees = [] #Empty list used as storage

        #Loops through the amount of trees given
        for trees in range(self.n_estimators):
            #Creates a bootstrap sample from dataset X
            indices = np.random.choice(len(X), size= len(X), replace = True)
            X_bootstrap = X[indices]
            y_bootstrap = y[indices]

            #Creates a tree
            tree = DecisionTree(max_depth = self.max_depth, criterion = self.criterion)
            #Then trains the tree on the bootstrap sample
            tree.fit(X_bootstrap, y_bootstrap)
            #Adds trained tree into forest
            self.trees.append(tree)



    def predict(self, X: np.ndarray) -> np.ndarray:
    
        tree_predictons = []    #Empty list used as storage

        #For each tree in forest add the predictions into list
        for tree in self.trees:
            tree_predictons.append(tree.predict(X))

        tree_predictons = np.array(tree_predictons) # Turns list into NumPy array

        final_predictions = []  # Empty list used as storage

        #Applies majority voting for each sample 
        for i in range(tree_predictons.shape[1]):
            sample_prediciton = tree_predictons[:, i] #Gets the predictions from all the trees
            final_prediction = np.bincount(sample_prediciton).argmax()  # Applies majority voting
            final_predictions.append(final_prediction)

        #Returns a NumPy array with all the final predictions 
        return np.array(final_predictions)
    
    
    def score(self, X, y):
        '''
        Calculates the accuracy of the model
        '''
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)


if __name__ == "__main__":
    # Test the RandomForest class on a synthetic dataset
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    seed = 0

    np.random.seed(seed)

    X, y = make_classification(
        n_samples=100, n_features=10, random_state=seed, n_classes=2
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=seed, shuffle=True
    )

    rf = RandomForest(
        n_estimators=20, max_depth=5, criterion="entropy", max_features="sqrt"
    )
    rf.fit(X_train, y_train)

    print(f"Training accuracy: {accuracy_score(y_train, rf.predict(X_train))}")
    print(f"Validation accuracy: {accuracy_score(y_val, rf.predict(X_val))}")
