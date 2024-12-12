import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow_recommenders as tfrs
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.losses import MeanSquaredError
from constants import (
    source, stage, headcount, annual_revenue, department, sales_rep_id,
    years_of_experience, avg_headcount_bin, avg_revenue_bin, avg_stage_frequency, 
    stage_frequency_ratio, timestamp, account_id, deal_id, stage_probability, lead_count, 
    company, name, industry, gender, feedback, stage_count, avg_headcount, avg_revenue, 
    total_stage_count, avg_total_stage_util, interaction, cos_sim_score, lead_count_threshold, 
    top_k, days_limit
)

class Preprocessor:
    """
    A utility class to preprocess the user and item data. It applies 
    one-hot encoding to categorical features and scales numerical features.
    
    Attributes:
        categorical_columns (list): List of categorical columns.
        numerical_columns (list): List of numerical columns.
        ohe (OneHotEncoder): One-hot encoder for categorical data.
        scaler (MinMaxScaler): Scaler for numerical data.
    """
    def __init__(self, categorical_columns, numerical_columns):
        self.categorical_columns = categorical_columns
        self.numerical_columns = numerical_columns
        self.ohe = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
        self.scaler = MinMaxScaler()

    def fit_transform(self, train_data):
        categorical_data = train_data[self.categorical_columns]
        categorical_ohe = self.ohe.fit_transform(categorical_data)
        numerical_data = train_data[self.numerical_columns]
        numerical_scaled = self.scaler.fit_transform(numerical_data)
        combined_features = np.hstack([numerical_scaled, categorical_ohe])
        return combined_features

    def transform(self, test_data):
        categorical_data = test_data[self.categorical_columns]
        categorical_ohe = self.ohe.transform(categorical_data)
        numerical_data = test_data[self.numerical_columns]
        numerical_scaled = self.scaler.transform(numerical_data)
        combined_features = np.hstack([numerical_scaled, categorical_ohe])
        return combined_features

class TwoTowerRecommendationModel(tfrs.models.Model):
    """
    A two-tower recommendation model for learning user and item embeddings 
    and recommending items based on cosine similarity.
    
    Attributes:
        user_input (np.ndarray): Preprocessed user input features.
        item_input (np.ndarray): Preprocessed item input features.
        embedding_size (int): Size of the embedding layers.
        dropout_rate (float): Dropout rate for embedding layers.
    """
    def __init__(self, user_input, item_input, embedding_size=223, dropout_rate=0.4):
        super().__init__()
        self.user_input = user_input 
        self.item_input = item_input

        self.user_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(user_input.shape[1],)),
            tf.keras.layers.Dense(embedding_size, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
        ])
        self.item_embedding = tf.keras.Sequential([
            tf.keras.layers.Input(shape=(item_input.shape[1],)),
            tf.keras.layers.Dense(embedding_size, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
        ])
        self.recommendation_layer = tf.keras.layers.Dot(axes=1)

    def call(self, inputs):
        """
        Defines the forward pass of the model for user and item embeddings.

        Args:
            inputs (tuple): Tuple containing user and item features.

        Returns:
            tf.Tensor: Dot product (cosine similarity) of user and item embeddings.
        """
        users, items = inputs
        user_embedding = self.user_embedding(users)
        item_embedding = self.item_embedding(items)
        return tf.keras.layers.Dot(axes=1)([user_embedding, item_embedding])

    def compute_loss(self, inputs, training=False):
        """
        Computes the loss for the model using mean squared error (MSE) between 
        actual interactions and predicted cosine similarities.

        Args:
            inputs (tuple): Tuple containing user, item, and interaction values.
            training (bool): Flag indicating if the model is in training mode.

        Returns:
            tf.Tensor: The computed loss.
        """
        users, items, interactions = inputs
        user_embeddings = self.user_embedding(users)
        item_embeddings = self.item_embedding(items)
        user_embeddings_normalized = tf.nn.l2_normalize(user_embeddings, axis=1)
        item_embeddings_normalized = tf.nn.l2_normalize(item_embeddings, axis=1)
        cosine_similarity = tf.keras.layers.Dot(axes=1)([user_embeddings_normalized, item_embeddings_normalized])
        mse_loss = MeanSquaredError()
        loss = mse_loss(interactions, cosine_similarity)
        return loss

    def train_model(self, train_dataset, learning_rate=0.0008, epochs=27):
        """
        Trains the recommendation model.

        Args:
            train_dataset (tf.data.Dataset): Dataset containing user and item features and interactions.
            learning_rate (float): Learning rate for the optimizer.
            epochs (int): Number of epochs to train the model.

        Returns:
            TwoTowerRecommendationModel: Trained model.
        """
        self.compile(optimizer=RMSprop(learning_rate=learning_rate), loss=self.compute_loss)
        self.fit(train_dataset, epochs=epochs)
        return self
    
    def recommend_items_for_new_user(self, new_user, ohe_leads, scaler_leads, item_embeddings, item_details, user_count_dict):
        """
        Recommends items for a new user based on their features and the cosine 
        similarity between user and item embeddings.

        Args:
            new_user (dict): Dictionary of new user features.
            ohe_leads (OneHotEncoder): OneHotEncoder for user categorical data.
            scaler_leads (MinMaxScaler): MinMaxScaler for user numerical data.
            item_embeddings (tf.Tensor): Pretrained item embeddings.
            item_details (DataFrame): DataFrame containing details of the items.
            user_count_dict (dict): Dictionary containing the count of users for each item.

        Returns:
            DataFrame: DataFrame containing the top k recommended items for the user with threshold=lead_count_threshold
        """
        new_user_df = pd.DataFrame([new_user])
        new_user_categorical = ohe_leads.transform(new_user_df[[source, stage]])
        new_user_numerical = scaler_leads.transform(new_user_df[[headcount, annual_revenue]])
        new_user_combined = np.hstack([new_user_numerical, new_user_categorical])
        new_user_combined_tensor = tf.convert_to_tensor(new_user_combined, dtype=tf.float32)
        new_user_embedding = self.user_embedding(new_user_combined_tensor)
        new_user_embedding_normalized = tf.nn.l2_normalize(new_user_embedding, axis=1)
        item_embeddings_normalized = tf.nn.l2_normalize(item_embeddings, axis=1)
        cosine_similarities = tf.linalg.matmul(new_user_embedding_normalized, item_embeddings_normalized, transpose_b=True)
        sorted_indices = tf.argsort(cosine_similarities, direction='DESCENDING').numpy().flatten()

        top_recommendations = []
        general_recommendations = []
        top_positions_filled = 0

        for idx in sorted_indices:
            item_id = item_details.iloc[idx][sales_rep_id]
            current_user_count = user_count_dict.get(item_id, 0)
            item_data = {
                sales_rep_id: item_id,
                department: item_details.iloc[idx][department],
                cos_sim_score: cosine_similarities.numpy().flatten()[idx],
                lead_count: current_user_count
            }

            if top_positions_filled < top_k:
                if current_user_count <= lead_count_threshold:
                    top_recommendations.append(item_data)
                    top_positions_filled += 1
                else:
                    continue
            else:
                general_recommendations.append(item_data)

            if len(top_recommendations) + len(general_recommendations) >= top_k:
                break

        final_recommendations = top_recommendations + general_recommendations[:top_k - len(top_recommendations)]
        return pd.DataFrame(final_recommendations)

class Utility:
    """
    A utility class for managing and processing sales rep recommendation data.
    
    This class includes methods for filtering recent unique days from a dataset, 
    calculating user counts per item, collecting user feedback, and automating 
    the feedback process to update model gradients based on user feedback.
    """
    def __init__(self):
        pass
    def __filter_latest_unique_days(self, df):
        """
        Filters the DataFrame to retain rows from the latest unique days 
        based on the specified timestamp column and days limit.
        
        Args:
            df (pd.DataFrame): The DataFrame containing user activity data with timestamp
        
        Returns:
            pd.DataFrame: A filtered DataFrame containing unique days.
        """
        df[timestamp] = pd.to_datetime(df[timestamp])
        df_sorted = df.sort_values(by=timestamp, ascending=False)

        unique_days = set()
        filtered_rows = []

        for _, row in df_sorted.iterrows():
            current_day = row[timestamp].date()
            if current_day not in unique_days:
                unique_days.add(current_day)
            filtered_rows.append(row)
            if len(unique_days) == days_limit:
                break
        df_filtered = pd.DataFrame(filtered_rows)
        return df_filtered[[account_id, sales_rep_id, timestamp]]

    def get_item_user_counts(self, df):
        """
        Computes the count of unique users for each sales rep based on the 
        filtered DataFrame limited to the latest unique days.
        
        Args:
            df (pd.DataFrame): The DataFrame containing user activity data with timestamp
        
        Returns:
            dict: A dictionary mapping sales rep IDs to their respective user counts.
        """
        df_filtered = self.__filter_latest_unique_days(df)
        unique_activities = df_filtered[[account_id, sales_rep_id]].drop_duplicates()

        user_count_per_item = unique_activities.groupby(sales_rep_id).size().reset_index(name=lead_count)
        user_count_dict = user_count_per_item.set_index(sales_rep_id)[lead_count].to_dict()

        return user_count_dict

    def __collect_user_feedback(self, recommended_items):
        """
        Collects feedback from the user for the recommended sales reps and 
        stores it in a dictionary.
        
        Args:
            recommended_items (pd.DataFrame): DataFrame containing recommended items.
        
        Returns:
            dict: A dictionary mapping indices to user feedback values.
        """
        feedback_dict = {}
        print("Provide feedback for the recommended items:")

        for idx, row in recommended_items.iterrows():
            print(f"\n Sales Rep ID: {row[sales_rep_id]}, Department: {row[department]}, LeadCount: {row[lead_count]}")
            while True: 
                try:
                    feedback = input(f"Enter feedback for Sales Rep ID {row[sales_rep_id]} (press enter to skip): ")
                    if feedback.strip() != "":
                        feedback_dict[idx] = float(feedback)
                    else:
                        feedback_dict[idx] = None
                    break  
                except ValueError:
                    print("Invalid input. Please provide a numeric value.")
        return feedback_dict

    def automate_feedback_and_update_gradients(self, new_user, recommended_items, model, ohe_users, scaler_users, item_data, ohe_items, scaler_items, item_data_tensor):
        """
        Automates the feedback collection process, updates the model gradients 
        based on user feedback, and returns updated item embeddings.
        
        Args:
            new_user (dict): A dictionary containing the new user's information.
            recommended_items (pd.DataFrame): DataFrame containing recommended items.
            model (tf.keras.Model): The model to be updated with user feedback.
            ohe_users (OneHotEncoder): One-hot encoder for user categorical features.
            scaler_users (StandardScaler): Scaler for user numerical features.
            item_data (pd.DataFrame): DataFrame containing item (sales rep) data.
            ohe_items (OneHotEncoder): One-hot encoder for item categorical features.
            scaler_items (StandardScaler): Scaler for item numerical features.
            item_data_tensor (tf.Tensor): Tensor containing item data for embedding.
        
        Returns:
            tf.Tensor: Updated item embeddings after applying feedback.
        """
        user_feedback = self.__collect_user_feedback(recommended_items)
        new_user_df = pd.DataFrame([new_user])
        new_user_categorical = ohe_users.transform(new_user_df[[source, stage]])
        new_user_numerical = scaler_users.transform(new_user_df[[headcount, annual_revenue]])
        new_user_combined = np.hstack([new_user_numerical, new_user_categorical])
        new_user_combined_tensor = tf.convert_to_tensor(new_user_combined, dtype=tf.float32)

        for item_idx, feedback in user_feedback.items():
            if feedback is not None:
                item_id = recommended_items.iloc[item_idx][sales_rep_id]
                item_row = item_data[item_data[sales_rep_id] == item_id]

                item_categorical = ohe_items.transform(item_row[[department, sales_rep_id, avg_headcount_bin, avg_revenue_bin]])
                item_numerical = scaler_items.transform(item_row[[years_of_experience, avg_stage_frequency, stage_frequency_ratio]])

                item_combined = np.hstack([item_numerical, item_categorical])
                item_combined_tensor = tf.convert_to_tensor(item_combined, dtype=tf.float32)

                with tf.GradientTape() as tape:
                    cosine_similarity = model((new_user_combined_tensor, item_combined_tensor))

                    mse_loss = tf.keras.losses.MeanSquaredError()
                    loss = mse_loss(tf.convert_to_tensor([[feedback]], dtype=tf.float32), cosine_similarity)

                gradients = tape.gradient(loss, model.trainable_variables)
                model.optimizer.apply_gradients(zip(gradients, model.trainable_variables))

                print(f"Updated model for sales_rep_id {item_id} with feedback: {feedback}")
        return model.item_embedding(item_data_tensor)
    
if __name__ == '__main__':
    account_data = pd.read_csv('Account_data.csv')
    sales_rep_data = pd.read_csv('Sales_rep_data.csv')
    activity_logs = pd.read_csv('Activity_logs.csv')
    original_data = activity_logs

    """
    Preprocess the activity logs to extract relevant features and derive 
    user feedback.

    Steps:
    1. Filter relevant columns from activity logs.
    2. Convert stage probability to numeric and identify entries with NaN values.
    3. Map feedback based on deal stages.
    4. Assign feedback to the activity logs.
    5. Merge account data with the activity logs to derive lead data.
    6. Calculate averages for sales representatives based on positive samples.
    7. Merge calculated metrics back into sales representative data.
    """

    activity_logs = activity_logs[[deal_id, account_id, stage, stage_probability, sales_rep_id]]
    account_data = account_data.drop(columns=[company, industry])
    sales_rep_data = sales_rep_data.drop(columns=[name, gender])

    activity_logs[stage_probability] = pd.to_numeric(activity_logs[stage_probability], errors='coerce')
    final_stage = activity_logs[activity_logs[stage_probability].isna()]

    feedback_map = {}
    for dealid in final_stage[deal_id].unique():
        last_stage = final_stage[final_stage[deal_id] == dealid]
        if not last_stage.empty:
            final_stage_info = last_stage.iloc[-1]
            if final_stage_info[stage] == 'Closed Won':
                feedback_map[dealid] = 1
            elif final_stage_info[stage] == 'Closed Lost':
                feedback_map[dealid] = 0

    def assign_feedback(row):
        dealid = row[deal_id]
        if pd.isna(row[stage_probability]):
            return feedback_map.get(dealid, np.nan)
        else:
            return np.nan

    activity_logs[feedback] = activity_logs.apply(assign_feedback, axis=1)
    activity_logs[feedback] = activity_logs.groupby(deal_id)[feedback].transform('first')
    activity_logs = activity_logs.drop(columns=[stage_probability])
    activity_logs = activity_logs[~activity_logs[stage].isin(['Closed Won', 'Closed Lost'])]
    lead_data = pd.merge(activity_logs, account_data, on=account_id, how='inner')

    """
    Calculate average headcount and revenue for sales representatives based 
    on positive samples from the lead data.

    This includes binning headcount and revenue for categorization.
    """

    positive_samples = lead_data[lead_data[feedback] == 1]
    sales_rep_averages = positive_samples.groupby(sales_rep_id).agg(
        avg_headcount=(headcount, 'mean'),
        avg_revenue=(annual_revenue, 'mean')
    ).reset_index()

    sales_rep_averages[avg_headcount_bin] = pd.cut(sales_rep_averages[avg_headcount],
                                                     bins=[0, 200, 600, 1000],
                                                     labels=['Small', 'Medium', 'Large'])

    sales_rep_averages[avg_revenue_bin] = pd.cut(sales_rep_averages[avg_revenue],
                                                   bins=[1000000, 15000000, 30000000, 50000000],
                                                   labels=['Low', 'Med', 'High'])

    sales_rep_data = sales_rep_data.drop(columns=[avg_headcount_bin, avg_revenue_bin], errors='ignore')

    """
    Calculate stage frequency for sales representatives and their average 
    stage frequency utility based on the positive samples.
    """

    stage_freq = positive_samples.groupby([sales_rep_id, deal_id]).size().reset_index(name=stage_count)
    avg_stage_freq_util = stage_freq.groupby(sales_rep_id)[stage_count].mean().reset_index(name=avg_stage_frequency)

    deal_stage_count_util = positive_samples.groupby(deal_id).size().reset_index(name=total_stage_count)
    sales_rep_deals_util = pd.merge(stage_freq[[sales_rep_id, deal_id]], deal_stage_count_util, on=deal_id, how='inner')
    avg_total_stages_util = sales_rep_deals_util.groupby(sales_rep_id)[total_stage_count].mean().reset_index(name=avg_total_stage_util)

    avg_stage_freq_util = pd.merge(avg_stage_freq_util, avg_total_stages_util, on=sales_rep_id, how='inner')
    avg_stage_freq_util[stage_frequency_ratio] = avg_stage_freq_util[avg_stage_frequency] / avg_stage_freq_util[avg_total_stage_util]

    sales_rep_data = pd.merge(sales_rep_data, avg_stage_freq_util[[sales_rep_id, avg_stage_frequency, stage_frequency_ratio]],
                            on=sales_rep_id, how='inner')

    sales_rep_data = pd.merge(sales_rep_data, sales_rep_averages[[sales_rep_id, avg_headcount_bin, avg_revenue_bin]],
                            on=sales_rep_id, how='inner')

    activity_logs = activity_logs.merge(sales_rep_data, on=sales_rep_id, how='inner').drop_duplicates()
    activity_logs = activity_logs.merge(account_data, on=account_id, how='inner')

    """
    Calculate the interaction column values for the activity logs and prepare 
    the final dataset for training.
    """

    activity_logs[interaction] = activity_logs.groupby([account_id, stage, sales_rep_id])[feedback].transform('mean')
    activity_logs = activity_logs.drop(columns=[deal_id, account_id, feedback]).drop_duplicates()

    user_categorical_columns = [source, stage]
    user_numerical_columns = [headcount, annual_revenue]
    item_categorical_columns = [department, sales_rep_id, avg_headcount_bin, avg_revenue_bin]
    item_numerical_columns = [years_of_experience, avg_stage_frequency, stage_frequency_ratio,]

    interaction_data = activity_logs[user_categorical_columns + user_numerical_columns + item_categorical_columns + item_numerical_columns + [interaction]]
    
    train_data, test_data = train_test_split(interaction_data, test_size=0.2, random_state=42)
    
    """
    Initialize preprocessor instances for both user and item features to 
    handle categorical and numerical transformations.
    """

    user_preprocessor = Preprocessor(categorical_columns=user_categorical_columns, numerical_columns=user_numerical_columns)
    item_preprocessor = Preprocessor(categorical_columns=item_categorical_columns, numerical_columns=item_numerical_columns)

    train_user_features = user_preprocessor.fit_transform(train_data[user_categorical_columns + user_numerical_columns])
    train_item_features = item_preprocessor.fit_transform(train_data[item_categorical_columns + item_numerical_columns])

    test_user_features = user_preprocessor.transform(test_data[user_categorical_columns + user_numerical_columns])
    test_item_features = item_preprocessor.transform(test_data[item_categorical_columns + item_numerical_columns])

    train_dataset = tf.data.Dataset.from_tensor_slices((train_user_features, train_item_features, train_data[interaction]))
    train_dataset = train_dataset.batch(32)

    test_dataset = tf.data.Dataset.from_tensor_slices((test_user_features, test_item_features, test_data[interaction]))
    test_dataset = test_dataset.batch(32)

    """
    Initialize the Two-Tower Recommendation Model and train it using the 
    training dataset.
    """
    model = TwoTowerRecommendationModel(
        user_input=train_user_features,
        item_input=train_item_features,
    )

    trained_model = model.train_model(train_dataset, learning_rate=0.0008, epochs=27)

    item_data = sales_rep_data
    sales_rep_features = item_data[item_categorical_columns + item_numerical_columns]
    item_data_categorical = sales_rep_features[item_categorical_columns]
    item_data_numerical = sales_rep_features[item_numerical_columns]

    item_data_categorical_ohe = item_preprocessor.ohe.transform(item_data_categorical)
    item_data_numerical_scaled = item_preprocessor.scaler.transform(item_data_numerical)
    item_data_preprocessed = np.hstack([item_data_numerical_scaled, item_data_categorical_ohe])
    item_data_tensor = tf.convert_to_tensor(item_data_preprocessed, dtype=tf.float32)
    item_embeddings = trained_model.item_embedding(item_data_tensor)

    """
    Initialize the Utility class to handle load balancing and feedback mechanism
    """
    utility = Utility()
    user_count_dict = utility.get_item_user_counts(original_data)

    new_user = {
        source: 'Web Form',
        stage: 'Qualification',
        headcount: 170,
        annual_revenue: 10700000
    }
    """
    Obtain the top 3 recommended items for the new user using the trained 
    model and preprocessed item embeddings.
    """
    top_3_items = model.recommend_items_for_new_user (
    new_user, 
    user_preprocessor.ohe, 
    user_preprocessor.scaler, 
    item_embeddings,
    item_data,  
    user_count_dict
    )
    print(top_3_items)

    """
    Automate the feedback collection process for the recommended items and 
    update the model's gradients based on the feedback received.
    """

    item_embeddings = utility.automate_feedback_and_update_gradients(
        new_user,               
        top_3_items,       
        model,                  
        user_preprocessor.ohe, 
        user_preprocessor.scaler, 
        item_data,          
        item_preprocessor.ohe,
        item_preprocessor.scaler,
        item_data_tensor
    )
    """
       Try calling recommend_items_for_new_user again to get updated recommendations after feedback"
    """
    top_3_items = model.recommend_items_for_new_user (
    new_user, 
    user_preprocessor.ohe, 
    user_preprocessor.scaler, 
    item_embeddings,
    item_data,  
    user_count_dict
    )
    print(top_3_items)