from django.db import models

class SentimentHistory(models.Model):
    user_text = models.TextField()
    predicted_sentiment = models.CharField(max_length=20)
    positive_prob = models.FloatField()
    neutral_prob = models.FloatField()
    negative_prob = models.FloatField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f"{self.predicted_sentiment} - {self.user_text[:40]}"