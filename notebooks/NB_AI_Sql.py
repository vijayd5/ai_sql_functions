# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql.window import Window

#schema
media_schema = (
    "review_content_id string, "
    "review string"
    )
#read csv file
df = spark.read.csv("/Volumes/aisql/default/raw/media_reviews.csv", header=True,schema=media_schema)
df.show(1,vertical=True)




# COMMAND ----------

# MAGIC %md
# MAGIC ### AI functions

# COMMAND ----------

current_schema = spark.catalog.currentDatabase()
print(f"Current Schema: {current_schema}")
current_catalog = spark.catalog.currentCatalog()
print(f"Full Namespace: {current_catalog}.{current_schema}")


# COMMAND ----------

# MAGIC %md
# MAGIC ### merge  non-ai feature)

# COMMAND ----------

# merge of all review rows per media_id
df_merged = (
    df.groupBy("review_content_id")\
               .agg(F.concat_ws(" ", F.collect_list("review"))\
               .alias("merged_review"),\
               F.count("review").alias("total_chunks")))
df_merged.show(1,vertical=True)


# COMMAND ----------

# Set the active Unity Catalog
spark.catalog.setCurrentCatalog("aisql")
# Set the active schema (database) within that catalog
spark.catalog.setCurrentDatabase("default")
#save into table 
df_merged.write.mode("overwrite").saveAsTable("media_reviews")

df_merged_read = spark.read.table("media_reviews")
display(df_merged_read.orderBy("review_content_id"))


# COMMAND ----------

#getting query
df_aiquery = spark.sql(
    "select review_content_id, merged_review from aisql.default.media_reviews where review_content_id = 'MED-REV-0001'"
)
#df_aiquery.show()
display(df_aiquery)

# COMMAND ----------

# MAGIC %md
# MAGIC ### ai_query

# COMMAND ----------

# MAGIC %sql
# MAGIC     select review_content_id, ai_query("databricks-meta-llama-3-3-70b-instruct",
# MAGIC                                    concat("summarize the given text in 10 words" , merged_review)) as ai_query  
# MAGIC                                    from aisql.default.media_reviews
# MAGIC                                 where review_content_id = 'MED-REV-0001'
# MAGIC                                 

# COMMAND ----------

# MAGIC %md
# MAGIC ### ai_query

# COMMAND ----------

#FUNCTION 1
# ai_query 
query = """
SELECT
  review_content_id,
  ai_query(
    'databricks-meta-llama-3-3-70b-instruct',
    concat('Summarize the given text in 10 words: ', merged_review)
  ) AS ai_summary
FROM aisql.default.media_reviews
"""
df_output = spark.sql(query)
#df_output.show(1,vertical=True)
display(df_output.orderBy("review_content_id"))


# COMMAND ----------

# MAGIC %md
# MAGIC ### ai_classify

# COMMAND ----------


#schema id, ingredient
ingre_schema= (
    "ingredient_id string, "
    "ingredient string"
    )
df_ig = spark.read.csv("/Volumes/aisql/default/raw/ingredient.csv", header=True,schema=ingre_schema)
df_ig.show(1,vertical=True)

# Set the active Unity Catalog
spark.catalog.setCurrentCatalog("aisql")
# Set the active schema (database) within that catalog
spark.catalog.setCurrentDatabase("default")
#save into table 
df_ig.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("ingridient")
query = "select * from aisql.default.ingridient"
df_ingridient = spark.sql(query)
display(df_ingridient)



# COMMAND ----------


#select ingredient_id, ingredient from aisql.default.ingridient
query = """
select ingredient,ai_classify(ingredient, array("spicy", "fresh", "nutty") ) as nature from aisql.default.ingridient
"""
df_ingredient = spark.sql(query)
#display(df_ingredient)

qry = """
select ingredient, ai_classify(ingredient, array( "spicy", "fresh", "nutty")) as nature,  ai_classify(ingredient, array(
    "Ground Rhizome Spice",
    "Whole Seed Spice",
    "Ground Spice Blend",
    "Whole Pod / Seed Spice",
    "Fresh Herb",
    "Oilseed / Nutty Seed"
)) as type from aisql.default.ingridient
"""
df_ingredient2 = spark.sql(qry)
display(df_ingredient2)


# COMMAND ----------

# MAGIC %md
# MAGIC ### ai extract,  sentiment 
# MAGIC ##### example for dictionary exploding or dictionary splitting to many columns

# COMMAND ----------

#
# schema info product	product_info	review
from pyspark.sql import functions as F
from pyspark.sql.window import Window

#schema
product_schema = (
    "product string, "
    "product_info string, "
    "product_review string"
    )
#read csv file
df_product = spark.read.csv("/Volumes/aisql/default/raw/products_sentiment.csv", header=True,schema=product_schema)
#df_product.show(1,vertical=True)
df_product.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable("products_sentiment")


df_review_summary = spark.sql("""select product, ai_query('databricks-meta-llama-3-3-70b-instruct',concat("summary of product info in 10 words: ", product_review) ) as product_rewiew_summary from aisql.default.products_sentiment""")
df_review_summary.show()

df_classify = spark.sql("""select product, ai_classify(product, array("organic", "non-organic")) as classify from aisql.default.products_sentiment""")
df_classify.show()


# COMMAND ----------

# MAGIC %sql
# MAGIC select product,ai_analyze_sentiment(product_review)  senti,
# MAGIC ai_extract(product_info, array('store_name','location','product','rating'))
# MAGIC from aisql.default.products_sentiment 
# MAGIC --where product ='Organic Cold-Pressed Extra Virgin Olive Oil'
# MAGIC
# MAGIC

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

#user defined function dictionary spiltting to many columns
qry = """
select product, product_review, ai_analyze_sentiment(product_review) as sentiment ,
ai_extract(product_info, array('store_name','location','product','rating')) extract_key
from aisql.default.products_sentiment """
df_senti = spark.sql(qry)
df_senti.show()
    




# COMMAND ----------


store_schema = StructType([
    StructField("store_name", StringType(), True),
    StructField("location", StringType(), True),
    StructField("product", StringType(), True),
    StructField("rating", StringType(), True)
])

parsed_df = df_senti.withColumn("product_json", F.from_json(F.to_json(F.col("extract_key")), store_schema))

df_output = parsed_df.select( "product","sentiment",   "product_review", 
    F.col("product_json.store_name").alias("store"),
    F.col("product_json.location").alias("location"),
    F.col("product_json.product").alias("product2"),
    F.col("product_json.rating").alias("rating")
    )

df_output.show()

df_output.write.saveAsTable("aisql.default.product_sentiment", overwrite=True)

df_chk = spark.sql("select * from aisql.default.product_sentiment")
display(df_chk.orderBy("product"))

# COMMAND ----------

# DBTITLE 1,direct struct field access (simpler version)
#SIMPLER: direct struct field access (no to_json/from_json round-trip needed)
#ai_extract already returns a STRUCT, so fields can be selected directly with dot notation
df_output_direct = df_senti.select(
    "product",
    "sentiment",
    F.col("extract_key.store_name").alias("store"),
    F.col("extract_key.location").alias("location"),
    F.col("extract_key.product").alias("product2"),
    F.col("extract_key.rating").alias("rating")
).filter(F.col("rating").isNotNull())

display(df_output_direct)



# COMMAND ----------

# MAGIC %md
# MAGIC ### ai_mask, ai_summarize, ai_translate

# COMMAND ----------


df_chk = spark.sql("select * from aisql.default.product_sentiment")
#display(df_chk.orderBy("product"))

qry = """
select product, rating, sentiment, location, 
product_review, ai_translate(product2, 'hi') product2, 
ai_translate(ai_summarize(ai_mask(product_review, array('store_name','location','product','rating')),10),'hi') review_masked_translated
from aisql.default.product_sentiment """
df_senti_masked = spark.sql(qry)
#df_senti_masked.show()
display(df_senti_masked)

#df_senti_masked.createOrReplaceView("aisql.default.def_sentiment_masked_hindi")



# COMMAND ----------

# MAGIC %md
# MAGIC ### simkilarity
# MAGIC

# COMMAND ----------



# COMMAND ----------

$md
### dummy table

# COMMAND ----------

df = spark.sql("""select ai_translate(
    'vijayakumar is good with data bricks','hi') """)
df.show()

df1 = spark.sql("""select ai_classify('spicy vada', array('sweet','spicy')) """)
df1.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ### similarity

# COMMAND ----------

from pyspark.sql import functions as F
# Define your in-memory data collection (list of tuples or rows)
data = [
    (1, "Organic Cold-Pressed Extra Virgin Olive Oil", "cooking oil"),
    (2, "Single-Origin Malabar Black Peppercorns", "whole spice"),
    (3, "Artisanal Kashmiri Mongra Saffron", "premium spice"),
    (4, "Stone-Ground Organic Turmeric Powder", "ground spice")
]

# Define column schema
columns = ["id", "product_name", "category"]

# Create the Spark DataFrame from the collection
df = spark.createDataFrame(data, schema=columns)
#df.show(truncate=False)

df.createOrReplaceTempView("my_view")

# 2. Now you can immediately query it using Spark SQL
result_df = spark.sql("""SELECT x.product_name, y.product_name, 
    round((ai_similarity(x.product_name, y.product_name)*10),2) 
    as match_rating FROM my_view x, my_view y 
    where x.product_name != y.product_name""")
result_df.show(truncate=False)


# COMMAND ----------

array = ["this is not working ",
         " I have seen her yesterday.",
         "He didn’t finished his homework.",
         "This sentence have some mistake "]
stat_schema = ("sentence string")

df = spark.createDataFrame(array, schema=stat_schema)
#df.show()

df.createOrReplaceTempView("grammer_view")
df_output = spark.sql("""select sentence, ai_fix_grammar(sentence) from grammer_view""")
display(df_output)

# COMMAND ----------

array = ["how to check email address is valid or not, respond in 10 words",
         " best travel destinations list, respond in 10 words",
         "weather details today of indian cities in 10 words",
         "nifty 50 stock market top gainers and top loossers symboles and their values  respond in 40 words "]
stat_schema = ("sentence string")

df = spark.createDataFrame(array, schema=stat_schema)
#df.show()

df.createOrReplaceTempView("questions_view")
df_output = spark.sql("""select sentence, ai_gen(sentence) from questions_view""")
display(df_output)
df_output.show(5, vertical=True, truncate=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ### parse pdf ai

# COMMAND ----------

# DBTITLE 1,ai parse pdf
import json
#ai parse pdf
# Set the active Unity Catalog
spark.catalog.setCurrentCatalog("aisql")
# Set the active schema (database) within that catalog
spark.catalog.setCurrentDatabase("default")
#save into table 

from pyspark.sql.functions import col, expr

# Read PDF file(s) as binary bytes from a Unity Catalog Volume
df = (
    spark.read.format("binaryFile")
    .load("/Volumes/aisql/default/raw/sample.pdf")
    .withColumn("parsed", expr("ai_parse_document(content)")))

df_new = df.select(
        "path",
        expr("parsed:document:pages AS pages"),
        expr("parsed:document:elements AS elements"),
        expr("parsed:error_status AS error_status"),
        expr("parsed:metadata AS metadata")
    )
#display(df_new.count())

json_rows = df_new.selectExpr("to_json(metadata) as json_str").collect()
display(len(json_rows))
parsed_results = [json.loads(row.json_str) for row in json_rows]

# parsed_results is a list of dicts with a null field, so display() can't infer a schema for it
# (CANNOT_DETERMINE_TYPE). Give Spark an explicit schema instead.
display( spark.createDataFrame(parsed_results, "file_metadata string, id string, version string"))



# COMMAND ----------

# MAGIC %md
# MAGIC #### pdf json reading posexplode

# COMMAND ----------

from pyspark.sql.functions import expr, concat_ws, collect_list
# read pdf
df = (
    spark.read.format("binaryFile")
    .load("/Volumes/aisql/default/raw/sample.pdf")
    .withColumn("parsed", expr("ai_parse_document(content)"))
)

# 1. Flatten the elements array so each element becomes its own row
elements_df = df.select(
    "path",
    expr(
        "posexplode(cast(parsed:document:elements as array<variant>)) as (element_index, elem)"
    ),
).select(
    "path",
    expr("elem:id::int AS element_id"),
    expr("elem:type::string AS element_type"),
    expr("elem:content::string AS content"),
    expr("elem:confidence::float AS confidence"),
    expr("elem:description::string AS description"),
    expr("elem:bbox AS bbox"),
)

# 2. Write the resulting DataFrame to a Delta table
elements_df.write.format("delta").mode("overwrite").option(
    "mergeSchema", "true"
).saveAsTable("aisql.default.parsed_pdf_elements")

df = spark.sql(
    """select path, ai_summarize(content) from aisql.default.parsed_pdf_elements where element_type = 'text'    """
)

para_df = spark.sql(
    """ select* from aisql.default.parsed_pdf_elements """
)
reconstructed_df = (
    para_df
    .orderBy("path") # Preserve reading order
    .groupBy("path")
    .agg(concat_ws("\n\n", collect_list("content")).alias("full_text"))
)
#reconstructed_df.show()
display(reconstructed_df.select("full_text"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### data frame join

# COMMAND ----------

from pyspark.sql.functions import col, array, struct, lit, initcap

# department dataframe

from pyspark.sql import SparkSession

# Initialize Spark session
spark = SparkSession.builder.appName("EmployeeHierarchy").getOrCreate()

# 25 employees dataset with hierarchy
employee_data = [
    # Top-level Management
    (100, "Robert", 150000.0, "Director", 101, None),
    # Mid-Level Managers (Reports to 100)
    (101, "Emily", 120000.0, "Manager", 101, 100),
    (102, "David", 110000.0, "Manager", 102, 100),
    (103, "Frank", 115000.0, "Manager", 103, 100),
    (104, "Grace", 112000.0, "Manager", 104, 100),
    # Senior Staff / Leads (Reports to respective Managers)
    (105, "Henry", 90000.0, "Developer", 101, 101),
    (106, "Isabel", 85000.0, "Analyst", 101, 101),
    (107, "Jacky", 95000.0, "Engineer", 101, 101),
    (108, "Karen", 88000.0, "Designer", 102, 102),
    (109, "Larry", 91000.0, "Analyst", 102, 102),
    (110, "Molly", 87000.0, "HR Lead", 103, 103),
    (111, "Nathan", 89000.0, "Consultant", 103, 103),
    (112, "Olivia", 93000.0, "Engineer", 104, 104),
    (113, "Peter", 86000.0, "Analyst", 104, 104),
    # Junior Staff / Contributors (Reports to Seniors)
    (114, "Quinn", 75000.0, "Developer", 101, 105),
    (115, "Rachel", 78000.0, "Developer", 101, 105),
    (116, "Samuel", 74000.0, "Analyst", 102, 108),
    (117, "Teresa", 76000.0, "Analyst", 102, 108),
    (118, "Victor", 79000.0, "HR Lead", 103, 110),
    (119, "Walter", 72000.0, "Engineer", 104, 112),
    (120, "Xavier", 71000.0, "Developer", 101, 106),
    (121, "Yvonne", 73000.0, "Designer", 102, 109),
    (122, "Zachary", 70000.0, "Analyst", 103, 111),
    (123, "Aaron", 74000.0, "Engineer", 104, 113),
    (124, "Brenda", 72000.0, "Developer", 104, 119),
]

# Define schema columns
emp_columns = ["id", "name", "sal", "job", "dept_id", "manager_id"]

# Create DataFrame
emp_df = spark.createDataFrame(employee_data, emp_columns)

# Display all 25 rows without truncation
#emp_df.show(4, truncate=False)

# Define schema columns
dept_columns = ["id", "name"]
dept_array = [(101, "sales"), (102, "finance"), (103, "admin"), (104, "production")]

dept_df = spark.createDataFrame(dept_array, dept_columns)
#dept_df.show(2, truncate=False)

# join department and employees
dep_emp_df = emp_df.join(dept_df, emp_df["dept_id"] == dept_df["id"], "inner").select(
    emp_df["id"].alias("emp_id"),
    emp_df["name"].alias("employee_name"),
    dept_df["name"].alias("department"),
    emp_df["sal"],
    emp_df["job"],
    emp_df["manager_id"],
)

# alias for emp_df as A and another set as B to perform self join
emp_df = dep_emp_df.alias("emp")
mgr_df = dep_emp_df.alias("mgr")

mgr_dep_emp_df = emp_df.join(
    mgr_df, emp_df["manager_id"] == mgr_df["emp_id"], "left"
).select(
    emp_df["emp_id"].alias("emp_id"),
    mgr_df["emp_id"].alias("mgr_id"),
    initcap(emp_df["employee_name"]).alias("employee_name"),
    initcap(mgr_df["employee_name"]).alias("manager_name"),
    emp_df["department"],
    emp_df["sal"],
    emp_df["job"],
)
#get mgr_id by count of employees
mgr_dep_emp_df = mgr_dep_emp_df.groupBy("manager_name").count().withColumnRenamed("count", "his_employees").join(mgr_dep_emp_df, "manager_name", "inner")
display(mgr_dep_emp_df)