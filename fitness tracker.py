import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os


class FitnessTracker:

    def __init__(self, filename="fitness_activities.csv"):
        self.filename = filename
        self.activities = []

        if os.path.exists(self.filename):
            self.df = pd.read_csv(self.filename)
            self.df = self.clean_data(self.df)
        else:
            self.df = pd.DataFrame(columns=[
                "Date", "Activity Type", "Duration", "Calories Burned"
            ])
            self.df.to_csv(self.filename, index=False)

    # Data Cleaning
    def clean_data(self, data):

        columns = [
            "Date", "Activity Type", "Duration", "Calories Burned"
        ]

        for column in columns:
            if column not in data.columns:
                data[column] = np.nan

        data = data[columns].copy()

        data["Date"] = pd.to_datetime(
            data["Date"], errors="coerce"
        )

        data["Activity Type"] = (
            data["Activity Type"].astype("string").str.strip()
        )

        data["Duration"] = pd.to_numeric(
            data["Duration"], errors="coerce"
        )

        data["Calories Burned"] = pd.to_numeric(
            data["Calories Burned"], errors="coerce"
        )

        data = data.dropna(subset=columns)

        data = data[
            (data["Activity Type"] != "") &
            (data["Duration"] > 0) &
            (data["Calories Burned"] > 0)
        ]

        data["Date"] = data["Date"].dt.strftime("%Y-%m-%d")

        data["Calories per Minute"] = (
            data["Calories Burned"] / data["Duration"]
        ).round(2)

        return data.reset_index(drop=True)

    # Save Data
    def save_data(self):
        self.df.to_csv(self.filename, index=False)

    # Log New Activity
    def log_activity(self, activity_type, duration, calories):

        new_activity = {
            "Date": pd.Timestamp.now().strftime("%Y-%m-%d"),
            "Activity Type": activity_type,
            "Duration": duration,
            "Calories Burned": calories
        }

        self.activities.append(new_activity)

        new_df = pd.DataFrame([new_activity])

        self.df = pd.concat(
            [self.df, new_df], ignore_index=True
        )

        self.df = self.clean_data(self.df)

        self.save_data()

        print("\nActivity Added Successfully!")

    # Calculate Fitness Metrics
    def calculate_metrics(self):

        if self.df.empty:
            print("\nNo Activity Data Available.")
            return

        calories = self.df["Calories Burned"].to_numpy()
        duration = self.df["Duration"].to_numpy()

        total_calories = np.sum(calories)
        average_duration = np.mean(duration)
        activity_frequency = len(self.df)
        total_duration = np.sum(duration)

        print("\n========== FITNESS METRICS ==========")

        print("Total Activities:", activity_frequency)

        print("Total Calories Burned:",
              round(total_calories, 2))

        print("Average Duration:",
              round(average_duration, 2), "Minutes")

        print("Total Exercise Time:",
              round(total_duration, 2), "Minutes")

        daily_calories = self.df.groupby(
            "Date"
        )["Calories Burned"].sum()

        if len(daily_calories) >= 2:

            first = daily_calories.iloc[0]
            last = daily_calories.iloc[-1]

            if first > 0:

                improvement = (
                    (last - first) / first
                ) * 100

                print("Percentage Change:",
                      round(improvement, 2), "%")

        print("=====================================")

    # Filter Activities
    def filter_activities(self, condition):

        if self.df.empty:
            print("\nNo Data Available.")
            return

        filtered = self.df.copy()

        if condition.get("type"):

            filtered = filtered[
                filtered["Activity Type"].str.lower()
                == condition["type"].lower()
            ]

        if condition.get("start_date"):

            filtered = filtered[
                pd.to_datetime(filtered["Date"]) >=
                pd.to_datetime(condition["start_date"])
            ]

        if condition.get("end_date"):

            filtered = filtered[
                pd.to_datetime(filtered["Date"]) <=
                pd.to_datetime(condition["end_date"])
            ]

        if filtered.empty:
            print("\nNo Matching Activities Found.")

        else:
            print("\n========== FILTERED DATA ==========")
            print(filtered.to_string(index=False))

        return filtered

    # Generate Fitness Report
    def generate_report(self):

        if self.df.empty:
            print("\nNo Data Available.")
            return

        print("\n========== FITNESS REPORT ==========")

        print(self.df.to_string(index=False))

        print("\nActivity Wise Summary:")

        summary = self.df.groupby(
            "Activity Type"
        ).agg(
            Total_Duration=("Duration", "sum"),
            Total_Calories=("Calories Burned", "sum"),
            Total_Sessions=("Activity Type", "count")
        )

        print(summary)

        temp = self.df.copy()

        temp["Date"] = pd.to_datetime(temp["Date"])

        temp["Week"] = (
            temp["Date"].dt.to_period("W").astype(str)
        )

        weekly = temp.groupby("Week").agg(
            Total_Duration=("Duration", "sum"),
            Total_Calories=("Calories Burned", "sum")
        )

        print("\nWeekly Activity Trend:")
        print(weekly)

        print("====================================")

    # Data Visualization
    def show_visualizations(self):

        if self.df.empty:
            print("\nNo Data Available For Charts.")
            return

        data = self.df.copy()

        data["Date"] = pd.to_datetime(data["Date"])

        # 1. Bar Chart

        activity_time = data.groupby(
            "Activity Type"
        )["Duration"].sum()

        plt.figure(figsize=(8, 5))

        activity_time.plot(kind="bar")

        plt.title("Time Spent on Each Activity")
        plt.xlabel("Activity Type")
        plt.ylabel("Duration (Minutes)")

        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

        # 2. Line Graph

        daily_calories = data.groupby(
            "Date"
        )["Calories Burned"].sum()

        plt.figure(figsize=(8, 5))

        plt.plot(
            daily_calories.index,
            daily_calories.values,
            marker="o"
        )

        plt.title("Calories Burned Over Time")
        plt.xlabel("Date")
        plt.ylabel("Calories Burned")

        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

        # 3. Pie Chart

        activity_count = data[
            "Activity Type"
        ].value_counts()

        plt.figure(figsize=(7, 7))

        plt.pie(
            activity_count.values,
            labels=activity_count.index,
            autopct="%1.1f%%",
            startangle=90
        )

        plt.title("Activity Percentage Distribution")

        plt.tight_layout()
        plt.show()

        # 4. Heatmap

        plt.figure(figsize=(6, 4))

        correlation = data[
            ["Duration", "Calories Burned"]
        ].corr()

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Duration and Calories Correlation")

        plt.tight_layout()
        plt.show()

    # User Input and Validation
    def add_activity_from_user(self):

        print("\n========== ADD NEW ACTIVITY ==========")

        while True:

            activity = input(
                "Enter Activity Type: "
            ).strip()

            if activity:
                break

            print("Activity Type Cannot Be Empty.")

        while True:

            try:
                duration = float(
                    input("Enter Duration (Minutes): ")
                )

                if duration > 0:
                    break

                print("Duration Must Be Positive.")

            except ValueError:
                print("Enter Valid Number.")

        while True:

            try:
                calories = float(
                    input("Enter Calories Burned: ")
                )

                if calories > 0:
                    break

                print("Calories Must Be Positive.")

            except ValueError:
                print("Enter Valid Number.")

        self.log_activity(
            activity.title(),
            duration,
            calories
        )

    # Filter Menu
    def filter_from_user(self):

        print("\n1. Filter By Activity Type")
        print("2. Filter By Date Range")

        choice = input("Enter Choice: ")

        if choice == "1":

            activity = input(
                "Enter Activity Type: "
            ).strip()

            self.filter_activities({
                "type": activity
            })

        elif choice == "2":

            start = input(
                "Enter Start Date (YYYY-MM-DD): "
            )

            end = input(
                "Enter End Date (YYYY-MM-DD): "
            )

            try:

                start = pd.to_datetime(
                    start, format="%Y-%m-%d"
                ).strftime("%Y-%m-%d")

                end = pd.to_datetime(
                    end, format="%Y-%m-%d"
                ).strftime("%Y-%m-%d")

                if start > end:
                    print("Invalid Date Range.")
                    return

                self.filter_activities({
                    "start_date": start,
                    "end_date": end
                })

            except ValueError:
                print("Invalid Date Format.")

        else:
            print("Invalid Choice.")


# Main Program

def main():

    tracker = FitnessTracker()

    while True:

        print("\n======================================")
        print("       PERSONAL FITNESS TRACKER")
        print("======================================")

        print("1. Add New Activity")
        print("2. View Fitness Metrics")
        print("3. Filter Activities")
        print("4. Generate Fitness Report")
        print("5. Show Charts")
        print("6. View All Activities")
        print("7. Exit")

        print("======================================")

        choice = input("Enter Your Choice: ")

        if choice == "1":

            tracker.add_activity_from_user()

        elif choice == "2":

            tracker.calculate_metrics()

        elif choice == "3":

            tracker.filter_from_user()

        elif choice == "4":

            tracker.generate_report()

        elif choice == "5":

            tracker.show_visualizations()

        elif choice == "6":

            if tracker.df.empty:
                print("No Activities Available.")

            else:
                print(tracker.df.to_string(index=False))

        elif choice == "7":

            print("\nThank You For Using Fitness Tracker!")
            break

        else:

            print("Invalid Choice! Enter 1 to 7.")


if __name__ == "__main__":

    main()