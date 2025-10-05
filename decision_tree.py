import numpy as np
from typing import Self
from typing import Tuple
import sklearn
from sklearn.metrics import accuracy_score


def count(y: np.ndarray) -> np.ndarray:
    """
    Count unique values in y and return the proportions of each class sorted by label in ascending order.
    Example:
        count(np.array([3, 0, 0, 1, 1, 1, 2, 2, 2, 2])) -> np.array([0.2, 0.3, 0.4, 0.1])
    """
    proportions = [] #Empty List used as storage
    for count in np.bincount(y):    #np.bincount to count occurences for each label y
        proportions.append(round(count/len(y), 2))  #Calculation of each label
    return np.array(proportions)


def gini_index(y: np.ndarray) -> float:
    """
    Return the Gini Index of a given NumPy array y.
    The forumla for the Gini Index is 1 - sum(probs^2), where probs are the proportions of each class in y.
    Example:
        gini_index(np.array([1, 1, 2, 2, 3, 3, 4, 4])) -> 0.75
    """
    sum = 0 
    for proportion in count(y):  #For each class proportion in dataset
        sum += np.square(proportion) #Accumulate Gini

    return 1 - sum  #Gini is represented as 1 - sum of squared proportions


def entropy(y: np.ndarray) -> float:
    """
    Return the entropy of a given NumPy array y.
    """
    entropy = 0 
    for element in count(y): #For each class proportion in dataset
        if element > 0:
            entropy += -element * np.log2(element) #Accumulate entropy
        else: continue #skipping 0
    return entropy


def split(x: np.ndarray, value: float) -> np.ndarray:
    """
    Return a boolean mask for the elements of x satisfying x <= value.
    Example:
        split(np.array([1, 2, 3, 4, 5, 2]), 3) -> np.array([True, True, True, False, False, True])
    """

    return x <= value #Returns Boolean mask based on value


def most_common(y: np.ndarray) -> int:
    """
    Return the most common element in y.
    Example:
        most_common(np.array([1, 2, 2, 3, 3, 3, 4, 4, 4, 4])) -> 4
    """

    return np.bincount(y).argmax()  #Returns the most frequent class



class Node:

    def __init__(
        self,
        feature: int = 0,
        threshold: float = 0.0,
        left: int | Self | None = None,
        right: int | Self | None = None,
        value: int | None = None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf(self) -> bool:
        return self.value is not None

class DecisionTree:
    def __init__(
        self,
        max_depth: int | None = None,
        criterion: str = "entropy", 
        max_features = None
    ) -> None:
        self.root = None
        self.criterion = criterion
        self.max_depth = max_depth
        self.max_features = max_features

    def get_params(self, deep=True):
        '''
        Returns the parameters from the tree
        '''
        return {"max_depth": self.max_depth, "criterion": self.criterion, "max_features": self.max_features}
    
    def set_params(self, **params):
        '''
        sets the parameters of the model
        '''
        #Loops through given parameters, and sets the attributes
        for key, value in params.items():
            setattr(self, key, value)
        return self
        
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ):
        '''
        Function that fits the tree to the data
        '''
        self.root = self.grow_tree(X, y, current_depth=0)

    def grow_tree(                   
        self,
        X: np.ndarray,
        y: np.ndarray,
        current_depth = 0
    ):
        '''
        Recursive function that builds the tree by splitting the nodes until one of the
        it is asked to stop. (Max depth, pure leaf etc)
        '''

        # Base case: stops splitting if the data is pure
        if len(np.unique(y)) == 1:
            return Node(value=y[0])
        
        # Base case: Stops if max depth has been met
        if self.max_depth is not None and current_depth >= self.max_depth:
            most_common_label = most_common(y)
            return Node(value = most_common_label)

        # Gets the best feature and threshold from best_split
        best_feature, best_threshold = self.best_split(X, y)

        # If no good split it returns a leaf noe with the most common label
        if best_feature is None or best_threshold is None:
            most_common_label = most_common(y)
            return Node(value=most_common_label)

        # Splits the data into left_elements and right_elements based on the best feature and threshold
        left_elements = split(X[:, best_feature], best_threshold)
        right_elements = np.logical_not(left_elements)

        # Takes the left and right datasets
        X_left, y_left = X[left_elements], y[left_elements]
        X_right, y_right = X[right_elements], y[right_elements]


        # If one split is empty it returns a leaf node with most common label
        if len(y_left) == 0 or len(y_right) == 0:
            most_common_label = most_common(y)
            return Node(value=most_common_label)
        
        # The recursive call that grows the left and right trees, and adds another depth
        left_subtree = self.grow_tree(X_left, y_left, current_depth + 1)
        right_subtree = self.grow_tree(X_right, y_right, current_depth + 1)

        # Returns a node with the best feature and threshold, and the left and right subtree
        return Node(feature = best_feature, threshold = best_threshold,left = left_subtree, right = right_subtree)


    def best_split(self, X: np.ndarray, y: np.ndarray) -> Tuple[int,float]:
        """
        This function finds the best feature and threshold to split the dataset. It selects the feature
        and threshold that minimizes the impurt, which is calculated from the criterion ('entropy' or 'gini')
        
        It returns a Tuple with the format [int,float]. Where the int is the best feature and the float is the
        best threshold. If it doesnt find the any valid splits, it returns the most common class in the dataset
        """
        best_feature = None
        best_threshold = None
        best_score = None


        n_features = int(X.shape[1]) # Gets the number of features from the set

        # This part determines how many features the split is gonna be based on. Which is determined by max_features
        if self.max_features == "sqrt":
            num_features_to_consider = int(np.sqrt(n_features))
        elif self.max_features == "log2":
            num_features_to_consider = int(np.log2(n_features))
        else:
            num_features_to_consider = int(n_features)
            
        # Makes sure atleast one feature is considered during the split
        if num_features_to_consider < 1:
            num_features_to_consider = 1  

        # Makes sure the dataset has a valid feature
        if n_features < 1:
            raise ValueError("Number of features must be greater than zero")

        # Randomly picks features based on num_features_to_consider
        features = np.random.choice(n_features, num_features_to_consider, replace=False).astype(int)

        # Loops through all the features to find the best feature to split on
        for feature in features:
            feature_value = X[:, feature] # Extracts the column of features
            unique_value = np.unique(feature_value) # Gets the unique features as these are usually the best to split on

            
            if self.criterion == 'entropy': # Makes sure it calcualtes the impurity with the right measure

                for threshold in unique_value: # Loops through all the unique values, and checks if it could be a optimal threshold
                    left_elements = split(X[:, feature], threshold) # Elements that are less or equal to threshold
                    right_elements = np.logical_not(left_elements) # Elements that er not less or equal to threshold
                    
                    # Skips the split if all elements are on one side
                    if np.sum(left_elements) == 0 or np.sum(right_elements) == 0:
                        continue
                    
                    # Calculates the impurity of each side with right measure
                    left_score = entropy(y[left_elements])
                    right_score = entropy(y[right_elements])
                    
                    # Then calculate the weighted impurity score
                    total_score = (np.sum(left_elements)/len(y)) * left_score + (np.sum(right_elements)/len(y)) * right_score

                    # If it is the first split or the current split has a better score, update the best feature and threshold
                    if best_score is None:
                        best_feature = feature
                        best_threshold = threshold
                        best_score = total_score
                    
                    elif total_score < best_score:
                        best_feature = feature
                        best_threshold = threshold
                        best_score = total_score

            elif self.criterion == 'gini': # Makes sure it calculates the impurity with the right measure

                for threshold in unique_value: # The same as the loop above
                    left_elements = split(X[:, feature], threshold)
                    right_elements = np.logical_not(left_elements)

                    if np.sum(left_elements) == 0 or np.sum(right_elements) == 0:
                        continue
                     
                    left_score = gini_index(y[left_elements])
                    right_score = gini_index(y[right_elements])

                    total_score = (np.sum(left_elements)/len(y)) * left_score + (np.sum(right_elements)/len(y)) * right_score

                    if best_score is None:
                        best_feature = feature
                        best_threshold = threshold
                        best_score = total_score

                    elif total_score < best_score:
                        best_feature = feature
                        best_threshold = threshold
                        best_score = total_score

        #If there are no valid splits found return the most common class
        if best_feature is None or best_threshold is None:
            most_common_class = most_common(y)
            return most_common_class

        return (best_feature, best_threshold) # Returns the best feature and threshold for the split


    
    def predict(self, X: np.ndarray) -> np.ndarray:
        '''
        Function that predicts the class labels for the elements in dataset X
        '''
        #Calling on the helper function and applies this to all elements in dataset
        return np.array([self._predict(x, self.root) for x in X])

    
    def _predict(self, x: np.ndarray, node: Node) -> int:
        '''
        Helper function that recursively traverses the tree to predict elements label
        '''
        
        if node is None:
            return
        #If node is a leaf return the label of the leaf
        elif node.is_leaf():
            return node.value
        
        #Checks feature value and determines whether to traverse left or right
        if x[node.feature] <= node.threshold:
            return self._predict(x, node.left)
        else: 
            return self._predict(x, node.right)
        
    def score(self, X, y):
        '''
        Calculates the accuracy of the model
        '''
        #predicts the label for the given dataset
        y_pred = self.predict(X)
        return accuracy_score(y, y_pred)
    

    
            



if __name__ == "__main__":
    # Test the DecisionTree class on a synthetic dataset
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

    # Expect the training accuracy to be 1.0 when max_depth=None
    rf = DecisionTree(max_depth=None, criterion="gini")
    rf.fit(X_train, y_train)

    print(f"Training accuracy: {accuracy_score(y_train, rf.predict(X_train))}")
    print(f"Root after fit: {rf.root}")

    print(f"Validation accuracy: {accuracy_score(y_val, rf.predict(X_val))}")
