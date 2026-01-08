#### 20250919
#### Friday

### Apurva Lisbeth Joseph
### E0322038

# CA 4
# Goodreads Review Dataset Analysis

# Loading libraries

library(dplyr)
library(tidytext)
library(stringr)
library(ggplot2)
library(wordcloud)
library(textstem)
library(RColorBrewer)
library(caret)
library(ldatuning)
library(topicmodels)
library(nnet)
library(e1071)
library(randomForest)
library(tidyverse)
library(tm)
library(MLmetrics)

# a) Importing Goodreads review dataset

csv_data <- read.csv(
  "D:/datasets/goodreads-books-reviews-290312/goodreads_train.csv",
  stringsAsFactors = FALSE,
  header = FALSE,
  sep = ",",
  skip = 1
)

head(csv_data, 5)

# Assigning column names
colnames(csv_data) <- c("user_id", "book_id", "review_id", "rating", "review_text", 
                        "date_added", "date_updated", "read_at", "started_at", 
                        "n_votes", "n_comments")
head(csv_data, 5)

top_reviews <- csv_data %>%
  arrange(desc(n_votes))

reviews <- top_reviews$review_text
head(reviews)

length(reviews)

reviews_small <- top_reviews %>%
  select(review_id, rating, review_text) %>%
  sample_n(1000) %>%
  mutate(document = row_number())

# b) Text Preprocessing

## 1. Create text corpus

corpus <- VCorpus(VectorSource(reviews_small$review_text))
cat("Original:\n", as.character(corpus[[1]]), "\n\n")

## 2. Convert to lowercase

corpus <- tm_map(
  corpus,
  content_transformer(tolower)
)

cat("After lowercase:\n", as.character(corpus[[1]]), "\n\n")

## 3. Remove punctuation

corpus <- tm_map(
  corpus,
  removePunctuation
)

cat("After removing punctuation:\n", as.character(corpus[[1]]), "\n\n")

## 4. Remove numbers

corpus <- tm_map(
  corpus,
  removeNumbers
)

cat("After removing numbers:\n", as.character(corpus[[1]]), "\n\n")

## 5. Perform lemmatization instead of stemming

corpus <- tm_map(
  corpus,
  content_transformer(lemmatize_strings)
)

cat("After lemmatization:\n", as.character(corpus[[1]]), "\n\n")

## 6. Remove stopwords

custom_stop <- c(
  "book", "books", "author", "read", "story", "character",
  "characters", "novel", "one", "like", "really", "time",
  "just", "much", "get", "love", "good", "bad", "even",
  "didnt", "know", "make", "feel", "think", "will", "can",
  "also", "thing", "end", "first", "way", "want", "see",
  "say", "come", "take", "give", "still", "lot", "little",
  "start", "people", "life", "world", "great", "enjoy",
  "favorite", "favourites", "favorites", "least", "best",
  "worst", "amazing", "boring", "interesting", "interest", 
  "plot", "plots", "storyline",
  "ending", "beginning", "middle", "part", "chapter",
  "chapters", "series", "trilogy", "sequel", "prequel",
  "installment", "very", "maybe", "kind", "sort",
  "stuff", "things", "everything", "nothing", "always",
  "never", "write", "wrote", "written", "writing", "find",
  "found", "felt", "feels", "thought", "looks", "looking",
  "look", "use", "used", "using", "made", "makes", "review",
  "reviews",
  "rating", "stars", "star", "finished", "finishing",
  "reread", "rereading", "reading", "reader", "readers",
  "readathon", "tbr", "copy", "edition", "doesnt", "rather",
  "wasnt", "cant", "couldnt", "though", "happen", "need",
  "now", "seem", "something", "two", "keep", "many", "try",
  "tell", "work", "back", "new", "page", "friend", "another",
  "spoiler", "leave", "right", "next", "become", "year",
  "ive", "begin", "shes", "hes", "mean", "long", "turn",
  "help", "definitely", "may", "quite", "actually", "point",
  "sure", "ever", "different", "expect", "thats", "real",
  "view", "day", "main", "every", "let", "yes", "away",
  "youre", "word", "last", "place", "since", "yet",
  "enough", "hide", "hard", "finish", "change", "put",
  "whole", "learn", "together", "absolutely", "must",
  "set", "wait", "especially", "big", "okay", "old", "perfect",
  "pick", "mind", "bite", "call", "theyre",
  "theres", "understand", "far", "around", "anything", "reason",
  "isnt", "fact", "moment", "talk", "idea", "everyone", "meet", 
  "person", "however", "probably", "show", "overall", "believe", 
  "although", "almost", "without", "scene", "someone", "sometimes"
)

all_stop <- c(stopwords("en"), custom_stop)

corpus <- tm_map(
  corpus,
  removeWords,
  all_stop
)

cat("After removing stopwords:\n", as.character(corpus[[1]]), "\n\n")

## 7. Remove extra whitespace

corpus <- tm_map(
  corpus,
  stripWhitespace
)

cat("After stripping whitespace:\n", as.character(corpus[[1]]), "\n\n")

# c) Vectorization

# Build DTM
dtm <- DocumentTermMatrix(corpus)

# Remove sparse terms (optional, to shrink size)
dtm <- removeSparseTerms(dtm, 0.99)  # keep terms in at least 1% of docs
dtm <- dtm[, !(colnames(dtm) %in% all_stop)]

# Find rows (docs) with zero terms
row_totals <- apply(dtm, 1, sum)

# Keep only docs with at least 1 word
dtm <- dtm[row_totals > 0, ]

freq <- colSums(as.matrix(dtm))
head(sort(freq, decreasing = TRUE), 20)

# d) Unsupervised Learning Task: Topic Modeling using LDA

# Find number of topics
#install.packages("ldatuning", type = "binary")

result <- FindTopicsNumber(
  dtm,
  topics = seq(2, 15, by = 1),
  metrics = c("Griffiths2004", "CaoJuan2009", "Arun2010", "Deveaud2014"),
  method = "Gibbs",
  control = list(seed = 123),
  mc.cores = 2L,
  verbose = TRUE
)

FindTopicsNumber_plot(result)

# install.packages("topicmodels")

# Fit LDA with k topics
set.seed(123)
lda_model <- LDA(dtm, k = 6, control = list(seed = 123))

# Word-topic probabilities (beta)
topics <- tidy(lda_model, matrix = "beta")

# Top words per topic
top_terms <- topics %>%
  group_by(topic) %>%
  slice_max(beta, n = 10) %>%
  ungroup()

# Plot
top_terms %>%
  ggplot(aes(x = reorder_within(term, beta, topic),
             y = beta, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  facet_wrap(~ topic, scales = "free") +
  coord_flip() +
  scale_x_reordered()

# Get gamma matrix
doc_topics <- tidy(lda_model, matrix = "gamma") %>%
  mutate(document = as.integer(document))

# Get the dominant topic per document (highest gamma)
doc_main_topic <- doc_topics %>%
  group_by(document) %>%
  slice_max(gamma, n = 1) %>%
  ungroup()

# Merge ratings into doc_main_topic
doc_main_topic <- doc_main_topic %>%
  left_join(reviews_small %>% select(document, rating), by = "document")

# Count main topics per rating
doc_main_topic %>%
  count(rating, topic) %>%
  ggplot(aes(x = factor(rating), y = n, fill = factor(topic))) +
  geom_col(position = "dodge", color = "black") +
  labs(x = "Rating", y = "Number of reviews", fill = "Topic")

# Topic distribution by rating
doc_main_topic %>%
  filter(rating >= 0) %>%
  count(rating, topic) %>%
  group_by(rating) %>%
  mutate(prop = n / sum(n)) %>%
  ggplot(aes(x = factor(rating), y = prop, fill = factor(topic))) +
  geom_col() +
  labs(x = "Rating", y = "Proportion of reviews", fill = "Topic")

# Rating distribution by topic
doc_main_topic %>%
  filter(rating >= 0) %>%
  count(topic, rating) %>%
  group_by(topic) %>%
  mutate(prop = n / sum(n)) %>%
  ggplot(aes(x = factor(topic), y = prop, fill = factor(rating))) +
  geom_col() +
  labs(x = "Topic", y = "Proportion of reviews", fill = "Rating") +
  theme_minimal() +
  theme(strip.text = element_text(face = "bold"))

# Word clouds for each topic
dev.new()

# Topic 1
with(subset(topics, topic == 1),
     wordcloud(term, beta, max.words = 30,
               colors = brewer.pal(8, "Dark2"), scale = c(3, 0.5)))

# Topic 2
with(subset(topics, topic == 2),
     wordcloud(term, beta, max.words = 30,
               colors = brewer.pal(8, "Dark2"), scale = c(3, 0.5)))

# Topic 3
with(subset(topics, topic == 3),
     wordcloud(term, beta, max.words = 30,
               colors = brewer.pal(8, "Dark2"), scale = c(3, 0.5)))

# Topic 4
with(subset(topics, topic == 4),
     wordcloud(term, beta, max.words = 30,
               colors = brewer.pal(8, "Dark2"), scale = c(3, 0.5)))

# Topic 5
with(subset(topics, topic == 5),
     wordcloud(term, beta, max.words = 30,
               colors = brewer.pal(8, "Dark2"), scale = c(3, 0.5)))

# Topic 6
with(subset(topics, topic == 6),
     wordcloud(term, beta, max.words = 30,
               colors = brewer.pal(8, "Dark2"), scale = c(3, 0.5)))

dev.off()

# Topic prevalence overall
doc_main_topic %>%
  count(topic) %>%
  ggplot(aes(x = factor(topic), y = n, fill = factor(topic))) +
  geom_col(show.legend = FALSE) +
  labs(x = "Topic", y = "Number of Reviews") +
  theme_minimal()

# Define mapping
topic_labels <- c(
  "1" = "Topic 1: Mystery",
  "2" = "Topic 2: Fantasy",
  "3" = "Topic 3: Drama",
  "4" = "Topic 4: Romance",
  "5" = "Topic 5: Thriller",
  "6" = "Topic 6: Family"
)

# Apply labels to your tidy topics data
top_terms <- top_terms %>%
  mutate(topic_label = topic_labels[as.character(topic)])

doc_main_topic <- doc_main_topic %>%
  mutate(topic_label = topic_labels[as.character(topic)])

# Bar plot with new labels
doc_main_topic %>%
  count(rating, topic_label) %>%
  ggplot(aes(x = topic_label, y = n, fill = factor(rating))) +
  geom_col(position = "dodge", color = "black") +
  labs(x = "Topic", y = "Number of reviews", fill = "Rating") +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# NEW

reviews_small <- top_reviews %>%
  select(review_id, rating, review_text, date_added) %>%
  sample_n(1000) %>%
  mutate(document = row_number())

#install.packages("lubridate", type = "binary")
library(lubridate)

reviews_small <- reviews_small %>%
  mutate(
    date_added_parsed = parse_date_time(
      date_added,
      orders = c("a b d H:M:S z Y", "b d Y", "Y-m-d")
    ),
    year = year(date_added_parsed)
  ) %>%
  filter(!is.na(year))

table(reviews_small$year)
head(reviews_small %>% select(date_added, date_added_parsed, year))

reviews_small <- reviews_small %>%
  mutate(
    month_year = format(date_added_parsed, "%Y-%m")
  )

topic_df <- cbind(reviews_small, topic_probs)

# Summarize topic proportions per year
topic_trends <- topic_df %>%
  group_by(year) %>%
  summarise(across(starts_with("Topic"), mean, na.rm = TRUE))
