from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Sample email data
emails = [
    "Win money now",
    "Limited time offer claim prize",
    "Meeting tomorrow at office",
    "Project discussion today",
    "Congratulations you won a lottery",
    "Let's schedule a meeting"
]

# Labels: 1 = Spam, 0 = Not Spam
labels = [1, 1, 0, 0, 1, 0]

# Convert text data into numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(emails)

# Train the model
model = MultinomialNB()
model.fit(X, labels)

# Test email
test_email = ["Win a free prize now"]

test_vector = vectorizer.transform(test_email)
prediction = model.predict(test_vector)

# Output result
if prediction[0] == 1:
    print("This email is Spam")
else:
    print("This email is Not Spam")
