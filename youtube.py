import streamlit as st
import pandas as pd
import nltk
import re
from googleapiclient.discovery import build
from textblob import TextBlob

nltk.download('punkt', quiet=True)

st.set_page_config(page_title="YouTube Comment Sentiment Analyzer", layout="wide")

st.title("YouTube Comment Sentiment Analyzer")
video_url = st.text_input("YouTube Link ya Video ID", placeholder="https://youtu.be/XXXX")

# Ads ke keywords
ADS_KEYWORDS = ['sponsor', 'ad', 'promo', 'discount', 'link in description', 'check out', 'use code']

def extract_video_id(url):
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    return url

def get_comments(youtube, video_id):
    comments = []
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100,
        textFormat="plainText"
    )
    response = request.execute()

    for item in response.get("items", []):
        comment = item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        comments.append(comment)
    return comments

def analyze_sentiment(comments):
    data = []
    for comment in comments:
        blob = TextBlob(comment)
        polarity = blob.sentiment.polarity
        if polarity > 0.1:
            sentiment = "Positive"
        elif polarity < -0.1:
            sentiment = "Negative"
        else:
            sentiment = "Neutral"
        data.append({"comment": comment, "sentiment": sentiment})
    return pd.DataFrame(data)

def check_ads(comment):
    comment_lower = comment.lower()
    return any(word in comment_lower for word in ADS_KEYWORDS)

if st.button("Analyze", type="primary"):
    if not video_url:
        st.error("Please enter a YouTube URL")
    else:
        try:
            # API key Streamlit secrets se lega, input me nahi puchhega
            api_key = st.secrets["YOUTUBE_API_KEY"]

            with st.spinner("Analyzing comments..."):
                youtube = build("youtube", "v3", developerKey=api_key)
                video_id = extract_video_id(video_url)
                comments = get_comments(youtube, video_id)
                df = analyze_sentiment(comments)

                # Overall Sentiment
                total = len(df)
                pos = len(df[df.sentiment=="Positive"])
                neg = len(df[df.sentiment=="Negative"])
                neu = len(df[df.sentiment=="Neutral"])

                st.write(f"**Video ID:** {video_id} **Total Comments Analyzed:** {total}")

                st.subheader("Overall Sentiment:")
                st.write(f"• Positive: {pos} ({pos/total*100:.1f}%)")
                st.write(f"• Negative: {neg} ({neg/total*100:.1f}%)")
                st.write(f"• Neutral: {neu} ({neu/total*100:.1f}%)")

                # Ads Analysis
                df['is_ad'] = df['comment'].apply(check_ads)
                ad_comments = df[df.is_ad==True]
                ad_count = len(ad_comments)
                ad_pos = len(ad_comments[ad_comments.sentiment=="Positive"])
                ad_neg = len(ad_comments[ad_comments.sentiment=="Negative"])

                st.subheader("Ads Analysis:")
                st.write(f"• Ad/Sponsor mention wale comments: {ad_count} ({ad_count/total*100:.1f}%)")
                if ad_count > 0:
                    st.write(f"• Ads wale comments mein: {ad_pos} Positive, {ad_neg} Negative")

                # Sample Comments
                st.subheader("Sample Comments")
                for i, row in df.head(3).iterrows():
                    st.write(row['comment'])
                    st.write("")

        except Exception as e:
            st.error(f"Error: {str(e)}")