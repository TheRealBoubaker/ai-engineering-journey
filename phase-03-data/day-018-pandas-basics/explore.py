import pandas as pd                  # "pd" = the standard nickname for pandas
import seaborn as sns

pd.set_option("display.width", 120)  # wider printing in the terminal

# ============ 1. LOAD ============
df = sns.load_dataset("titanic")     # downloads once, returns a DataFrame
# In real projects you'll mostly use: df = pd.read_csv("file.csv")


def title(text: str) -> None:
    print(f"\n{'=' * 10} {text} {'=' * 10}")


# ============ 2. FIRST LOOK (always do these 4 first!) ============
title("shape")
print(df.shape)                      # (rows, columns) -> (891, 15)

title("head: first 5 rows")
print(df.head())                     # .tail() = last 5 rows

title("info: columns, types, missing values")
df.info()                            # Non-Null Count < 891 means missing values!

title("describe: statistics of number columns")
print(df.describe().round(1))        # count, mean, std, min, max, quartiles


# ============ 3. SELECT COLUMNS ============
title("one column = a Series")
print(df["age"].head())

title("several columns = a DataFrame")
print(df[["sex", "age", "survived"]].head())   # ⚠️ DOUBLE brackets: a list of names


# ============ 4. SELECT ROWS: .loc and .iloc ============
title("iloc: by POSITION")
print(df.iloc[0])                    # first row (position 0)
print(df.iloc[0:3, 0:4])             # rows 0-2, columns 0-3 (end excluded, like Python)

title("loc: by LABEL (index + column names)")
print(df.loc[0:2, ["sex", "age", "fare"]])   # ⚠️ with loc, the end IS included (0, 1, 2)


# ============ 5. FILTER (boolean filter, like Day 17) ============
title("passengers older than 60")
print(df[df["age"] > 60][["sex", "age", "pclass", "survived"]].head())

title("women in 1st class (two conditions)")
women_first = df[(df["sex"] == "female") & (df["pclass"] == 1)]
print(f"{len(women_first)} passengers")
# & = AND, | = OR  ⚠️ each condition MUST be in parentheses


# ============ 6. SORT ============
title("5 most expensive tickets")
print(df.sort_values("fare", ascending=False)[["sex", "age", "pclass", "fare"]].head())


# ============ 7. COUNT + QUICK STATS ============
title("value_counts: how many in each category")
print(df["class"].value_counts())

title("survival rate overall")
print(f"{df['survived'].mean():.1%}")    # mean of 0/1 values = the % of 1s!

title("missing values per column")
print(df.isna().sum().sort_values(ascending=False))   # isna = True where empty


# ============ 8. FIRST INSIGHT: groupby ============
title("survival rate by sex")
print(df.groupby("sex")["survived"].mean().round(3))

title("survival rate by class")
print(df.groupby("class", observed=True)["survived"].mean().round(3))

title("survival rate by sex AND class")
print(df.groupby(["sex", "class"], observed=True)["survived"].mean().unstack().round(2))
# unstack = turn the inner group into columns -> a nice 2D table