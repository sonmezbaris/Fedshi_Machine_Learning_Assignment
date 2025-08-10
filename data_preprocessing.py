#!/usr/bin/env python3
"""
AI Recommendation System - Data Preprocessing Script

This script performs comprehensive data cleaning, preprocessing, and feature engineering
on the Books, Users, and Ratings datasets for the recommendation system.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import re
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, data_path='data/'):
        self.data_path = data_path
        self.books = None
        self.users = None
        self.ratings = None
        
    def load_data(self):
        """Load the raw datasets"""
        print("Loading datasets...")
        
        # Load with appropriate data types and handle mixed types
        self.books = pd.read_csv(f'{self.data_path}Books.csv', low_memory=False)
        self.users = pd.read_csv(f'{self.data_path}Users.csv')
        self.ratings = pd.read_csv(f'{self.data_path}Ratings.csv')
        
        print(f"Books dataset: {self.books.shape}")
        print(f"Users dataset: {self.users.shape}")
        print(f"Ratings dataset: {self.ratings.shape}")
        
    def analyze_data_quality(self):
        """Analyze data quality issues"""
        print("\n=== DATA QUALITY ANALYSIS ===")
        
        # Books analysis
        print("\nBOOKS DATASET:")
        print(f"Missing values: {self.books.isnull().sum().sum()}")
        print("Missing values by column:")
        print(self.books.isnull().sum())
        
        # Check for invalid years
        try:
            year_col = pd.to_numeric(self.books['Year-Of-Publication'], errors='coerce')
            invalid_years = year_col[(year_col < 1400) | (year_col > 2025)].count()
            print(f"Invalid publication years: {invalid_years}")
        except:
            print("Could not analyze publication years")
        
        # Users analysis
        print("\nUSERS DATASET:")
        print(f"Missing values: {self.users.isnull().sum().sum()}")
        print("Missing values by column:")
        print(self.users.isnull().sum())
        
        # Age analysis
        age_stats = self.users['Age'].describe()
        print("\nAge statistics:")
        print(age_stats)
        
        # Check for outliers in age
        q1 = self.users['Age'].quantile(0.25)
        q3 = self.users['Age'].quantile(0.75)
        iqr = q3 - q1
        outliers = self.users[(self.users['Age'] < q1 - 1.5*iqr) | 
                             (self.users['Age'] > q3 + 1.5*iqr)]['Age'].count()
        print(f"Age outliers (IQR method): {outliers}")
        
        # Ratings analysis
        print("\nRATINGS DATASET:")
        print(f"Missing values: {self.ratings.isnull().sum().sum()}")
        print("Rating distribution:")
        print(self.ratings['Book-Rating'].value_counts().sort_index())
        
        # Check for duplicates
        print(f"\nDuplicate ratings: {self.ratings.duplicated().sum()}")
        
    def clean_users_data(self):
        """Clean and preprocess users data"""
        print("\n=== CLEANING USERS DATA ===")
        
        # Calculate mean age for filling missing values
        mean_age = self.users['Age'].mean()
        print(f"Mean age (for filling missing values): {mean_age:.2f}")
        
        # Fill missing ages with mean
        missing_age_count = self.users['Age'].isnull().sum()
        self.users['Age'].fillna(mean_age, inplace=True)
        print(f"Filled {missing_age_count} missing age values with mean age ({mean_age:.2f})")
        
        # Handle age outliers (ages below 5 or above 100)
        outlier_mask = (self.users['Age'] < 5) | (self.users['Age'] > 100)
        outlier_count = outlier_mask.sum()
        self.users.loc[outlier_mask, 'Age'] = mean_age
        print(f"Replaced {outlier_count} age outliers with mean age")
        
        # Clean and standardize location data
        # Convert to lowercase and strip whitespace
        self.users['Location'] = self.users['Location'].str.lower().str.strip()
        
        # Extract country (last part after comma)
        self.users['Country'] = self.users['Location'].str.split(',').str[-1].str.strip()
        
        # Extract state/region (second to last part)
        location_parts = self.users['Location'].str.split(',')
        self.users['State'] = location_parts.apply(
            lambda x: x[-2].strip() if len(x) >= 2 else ''
        )
        
        # Extract city (first part)
        self.users['City'] = location_parts.str[0].str.strip()
        
        # Create age groups
        self.users['Age_Group'] = pd.cut(
            self.users['Age'], 
            bins=[0, 18, 25, 35, 50, 65, 100], 
            labels=['Under 18', '18-25', '26-35', '36-50', '51-65', 'Over 65']
        )
        
        print("Added location features: Country, State, City")
        print("Added Age_Group feature")
        
    def clean_books_data(self):
        """Clean and preprocess books data"""
        print("\n=== CLEANING BOOKS DATA ===")
        
        # Fill missing authors and publishers
        self.books['Book-Author'].fillna('Unknown Author', inplace=True)
        self.books['Publisher'].fillna('Unknown Publisher', inplace=True)
        
        # Clean publication years
        # Convert to numeric, replacing invalid values with median
        self.books['Year-Of-Publication'] = pd.to_numeric(
            self.books['Year-Of-Publication'], errors='coerce'
        )
        
        # Replace invalid years (before 1400 or after current year)
        current_year = datetime.now().year
        invalid_years = ((self.books['Year-Of-Publication'] < 1400) | 
                        (self.books['Year-Of-Publication'] > current_year))
        
        median_year = self.books['Year-Of-Publication'].median()
        self.books.loc[invalid_years, 'Year-Of-Publication'] = median_year
        
        print(f"Replaced {invalid_years.sum()} invalid publication years with median ({median_year})")
        
        # Clean book titles and author names
        self.books['Book-Title'] = self.books['Book-Title'].str.strip()
        self.books['Book-Author'] = self.books['Book-Author'].str.strip()
        self.books['Publisher'] = self.books['Publisher'].str.strip()
        
        # Remove duplicate books (same ISBN)
        initial_count = len(self.books)
        self.books = self.books.drop_duplicates(subset=['ISBN'], keep='first')
        print(f"Removed {initial_count - len(self.books)} duplicate books")
        
        # Create book age feature
        self.books['Book_Age'] = current_year - self.books['Year-Of-Publication']
        
        # Create decade feature
        self.books['Decade'] = (self.books['Year-Of-Publication'] // 10) * 10
        
        print("Added Book_Age and Decade features")
        
    def clean_ratings_data(self):
        """Clean and preprocess ratings data"""
        print("\n=== CLEANING RATINGS DATA ===")
        
        # Remove duplicate ratings (same user-book combination)
        initial_count = len(self.ratings)
        self.ratings = self.ratings.drop_duplicates(subset=['User-ID', 'ISBN'], keep='last')
        print(f"Removed {initial_count - len(self.ratings)} duplicate ratings")
        
        # Ensure ratings are within valid range (0-10)
        invalid_ratings = ((self.ratings['Book-Rating'] < 0) | 
                          (self.ratings['Book-Rating'] > 10))
        print(f"Invalid ratings found: {invalid_ratings.sum()}")
        
        # Remove invalid ratings
        if invalid_ratings.sum() > 0:
            self.ratings = self.ratings[~invalid_ratings]
            print(f"Removed {invalid_ratings.sum()} invalid ratings")
        
        # Create binary rating (1 for rating > 0, 0 for rating = 0)
        self.ratings['Is_Rated'] = (self.ratings['Book-Rating'] > 0).astype(int)
        
        # Create rating categories
        self.ratings['Rating_Category'] = pd.cut(
            self.ratings['Book-Rating'],
            bins=[-1, 0, 5, 7, 10],
            labels=['Not Rated', 'Low', 'Medium', 'High']
        )
        
        print("Added Is_Rated and Rating_Category features")
        
    def feature_engineering(self):
        """Create additional features for recommendation system"""
        print("\n=== FEATURE ENGINEERING ===")
        
        # User-based features
        user_stats = self.ratings.groupby('User-ID').agg({
            'Book-Rating': ['count', 'mean', 'std'],
            'Is_Rated': 'sum'
        }).round(2)
        
        user_stats.columns = ['Total_Ratings', 'Avg_Rating', 'Rating_Std', 'Active_Ratings']
        user_stats['Rating_Std'].fillna(0, inplace=True)
        
        # Book-based features
        book_stats = self.ratings.groupby('ISBN').agg({
            'Book-Rating': ['count', 'mean', 'std'],
            'User-ID': 'nunique'
        }).round(2)
        
        book_stats.columns = ['Rating_Count', 'Avg_Rating', 'Rating_Std', 'Unique_Users']
        book_stats['Rating_Std'].fillna(0, inplace=True)
        
        # Add popularity score (weighted rating)
        # Using IMDB formula: weighted rating = (v/(v+m)) * R + (m/(v+m)) * C
        # where v = number of votes, m = minimum votes, R = average rating, C = mean across all
        m = book_stats['Rating_Count'].quantile(0.75)  # minimum votes required
        C = self.ratings['Book-Rating'].mean()  # mean rating across all books
        
        book_stats['Popularity_Score'] = (
            (book_stats['Rating_Count'] / (book_stats['Rating_Count'] + m)) * book_stats['Avg_Rating'] +
            (m / (book_stats['Rating_Count'] + m)) * C
        )
        
        # Merge features back to main datasets
        self.users = self.users.merge(user_stats, left_on='User-ID', right_index=True, how='left')
        self.books = self.books.merge(book_stats, on='ISBN', how='left')
        
        # Fill NaN values for users/books with no ratings
        user_feature_cols = ['Total_Ratings', 'Avg_Rating', 'Rating_Std', 'Active_Ratings']
        book_feature_cols = ['Rating_Count', 'Avg_Rating', 'Rating_Std', 'Unique_Users', 'Popularity_Score']
        
        for col in user_feature_cols:
            self.users[col].fillna(0, inplace=True)
            
        for col in book_feature_cols:
            self.books[col].fillna(0, inplace=True)
        
        print(f"Added {len(user_feature_cols)} user-based features")
        print(f"Added {len(book_feature_cols)} book-based features")
        
        # Create user activity segments
        self.users['User_Activity'] = pd.cut(
            self.users['Total_Ratings'],
            bins=[-1, 0, 5, 20, 100, float('inf')],
            labels=['No Activity', 'Low', 'Medium', 'High', 'Very High']
        )
        
        # Create book popularity segments
        self.books['Book_Popularity'] = pd.cut(
            self.books['Rating_Count'],
            bins=[-1, 0, 5, 20, 100, float('inf')],
            labels=['Unknown', 'Niche', 'Moderate', 'Popular', 'Bestseller']
        )
        
        print("Added User_Activity and Book_Popularity segments")
        
    def create_final_datasets(self):
        """Create final cleaned datasets and summary statistics"""
        print("\n=== CREATING FINAL DATASETS ===")
        
        # Filter to only include users and books that appear in ratings
        valid_users = set(self.ratings['User-ID'].unique())
        valid_books = set(self.ratings['ISBN'].unique())
        
        # Filter datasets
        self.users_filtered = self.users[self.users['User-ID'].isin(valid_users)].copy()
        self.books_filtered = self.books[self.books['ISBN'].isin(valid_books)].copy()
        
        print(f"Filtered users: {len(self.users)} -> {len(self.users_filtered)}")
        print(f"Filtered books: {len(self.books)} -> {len(self.books_filtered)}")
        
        # Calculate sparsity without creating full matrix (memory efficient)
        unique_users = len(valid_users)
        unique_books = len(valid_books)
        total_possible_interactions = unique_users * unique_books
        actual_interactions = len(self.ratings)
        sparsity = (1 - actual_interactions / total_possible_interactions) * 100
        
        print(f"Dataset dimensions: {unique_users} users x {unique_books} books")
        print(f"Actual interactions: {actual_interactions:,}")
        print(f"Matrix sparsity: {sparsity:.2f}%")
        
        # Store sparsity for later use
        self.sparsity = sparsity
        
    def save_processed_data(self):
        """Save all processed datasets"""
        print("\n=== SAVING PROCESSED DATA ===")
        
        # Create processed data directory
        import os
        processed_dir = f"{self.data_path}processed/"
        os.makedirs(processed_dir, exist_ok=True)
        
        # Save datasets
        self.users_filtered.to_csv(f"{processed_dir}users_processed.csv", index=False)
        self.books_filtered.to_csv(f"{processed_dir}books_processed.csv", index=False)
        self.ratings.to_csv(f"{processed_dir}ratings_processed.csv", index=False)
        
        print(f"Saved processed datasets to {processed_dir}")
        
        # Save summary statistics
        with open(f"{processed_dir}processing_summary.txt", 'w') as f:
            f.write("AI Recommendation System - Data Processing Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Processing completed: {datetime.now()}\n\n")
            
            f.write("Final Dataset Shapes:\n")
            f.write(f"- Users: {self.users_filtered.shape}\n")
            f.write(f"- Books: {self.books_filtered.shape}\n")
            f.write(f"- Ratings: {self.ratings.shape}\n\n")
            
            f.write("Data Quality Improvements:\n")
            f.write(f"- Filled missing ages with mean: {mean_age:.2f}\n")
            f.write(f"- Matrix sparsity: {self.sparsity:.2f}%\n")
            f.write(f"- Rating distribution maintained\n\n")
            
            f.write("Features Added:\n")
            f.write("Users: Country, State, City, Age_Group, Total_Ratings, Avg_Rating, User_Activity\n")
            f.write("Books: Book_Age, Decade, Rating_Count, Avg_Rating, Popularity_Score, Book_Popularity\n")
            f.write("Ratings: Is_Rated, Rating_Category\n")
        
        print("Saved processing summary")
        
    def generate_data_report(self):
        """Generate a comprehensive data report"""
        print("\n=== GENERATING DATA REPORT ===")
        
        report = []
        report.append("AI Recommendation System - Data Processing Report")
        report.append("=" * 55)
        report.append("")
        
        # Dataset overview
        report.append("DATASET OVERVIEW:")
        report.append(f"Users: {len(self.users_filtered):,} unique users")
        report.append(f"Books: {len(self.books_filtered):,} unique books")
        report.append(f"Ratings: {len(self.ratings):,} total ratings")
        report.append(f"Sparsity: {self.sparsity:.2f}%")
        report.append("")
        
        # Age statistics
        report.append("USER AGE STATISTICS:")
        age_stats = self.users_filtered['Age'].describe()
        for stat, value in age_stats.items():
            report.append(f"{stat.capitalize()}: {value:.1f}")
        report.append("")
        
        # Rating distribution
        report.append("RATING DISTRIBUTION:")
        rating_dist = self.ratings['Book-Rating'].value_counts().sort_index()
        for rating, count in rating_dist.items():
            percentage = (count / len(self.ratings)) * 100
            report.append(f"Rating {rating}: {count:,} ({percentage:.1f}%)")
        report.append("")
        
        # Top countries
        report.append("TOP 10 COUNTRIES:")
        top_countries = self.users_filtered['Country'].value_counts().head(10)
        for country, count in top_countries.items():
            report.append(f"{country}: {count:,} users")
        report.append("")
        
        # Publication year distribution
        report.append("PUBLICATION DECADES:")
        decade_dist = self.books_filtered['Decade'].value_counts().sort_index()
        for decade, count in decade_dist.items():
            report.append(f"{int(decade)}s: {count:,} books")
        
        # Save report
        with open(f"{self.data_path}processed/data_report.txt", 'w') as f:
            f.write('\n'.join(report))
        
        print("Generated comprehensive data report")
        
        # Print key findings
        print("\nKEY FINDINGS:")
        print(f"- Successfully filled {missing_age_count:,} missing age values")
        print(f"- Dataset sparsity: {self.sparsity:.2f}% (typical for recommendation systems)")
        print(f"- Age range: {age_stats['min']:.0f} - {age_stats['max']:.0f} years")
        print(f"- Most common rating: {rating_dist.index[0]} ({rating_dist.iloc[0]:,} ratings)")
        
    def run_preprocessing(self):
        """Run the complete preprocessing pipeline"""
        print("Starting AI Recommendation System Data Preprocessing...")
        print("=" * 60)
        
        # Store for summary
        global mean_age, sparsity, missing_age_count
        
        # Load data
        self.load_data()
        
        # Analyze data quality
        self.analyze_data_quality()
        
        # Clean datasets
        missing_age_count = self.users['Age'].isnull().sum()
        mean_age = self.users['Age'].mean()
        
        self.clean_users_data()
        self.clean_books_data()
        self.clean_ratings_data()
        
        # Feature engineering
        self.feature_engineering()
        
        # Create final datasets
        self.create_final_datasets()
        
        # Sparsity already calculated in create_final_datasets
        
        # Save processed data
        self.save_processed_data()
        
        # Generate report
        self.generate_data_report()
        
        print("\n" + "=" * 60)
        print("Data preprocessing completed successfully!")
        print("Check the 'data/processed/' directory for cleaned datasets.")


if __name__ == "__main__":
    # Initialize and run preprocessing
    preprocessor = DataPreprocessor()
    preprocessor.run_preprocessing()
