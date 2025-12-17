import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

object WeatherAnalysis {

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("SriLanka-Weather-Analysis")
      .getOrCreate()


    // LOAD DATA FROM HDFS
    val weatherPath   = "hdfs://namenode:9000/weather/input/weatherDataEdited.csv"
    val locationPath  = "hdfs://namenode:9000/weather/input/locationData.csv"

    val weather = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(weatherPath)

    val location = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(locationPath)


    // CLEAN & ENRICH DATA
    val weather2 = weather
      .withColumn("date", to_date(from_unixtime(unix_timestamp(col("date"), "M/d/yyyy"))))
      .withColumn("year", year(col("date")))
      .withColumn("month", month(col("date")))
      .withColumn("week", weekofyear(col("date")))
      .withColumn("shortwave_radiation_sum", col("shortwave_radiation_sum").cast("double"))

    val df = weather2.join(location, Seq("location_id"), "left")


    // PERCENTAGE OF DAYS WITH SHORTWAVE RADIATION > 15 MJ/m²
    val df2 = df.withColumn(
      "radiation_gt_15",
      when(col("shortwave_radiation_sum") > 15, 1).otherwise(0)
    )

    val radiationResult = df2
      .groupBy("city_name", "year", "month")
      .agg(
        sum("radiation_gt_15").as("days_gt_15"),
        count("*").as("total_days")
      )
      .withColumn("percentage_gt_15",
        (col("days_gt_15") / col("total_days")) * 100
      )
      .orderBy("city_name", "year", "month")


    // WEEKLY MAX TEMP FOR HOTTEST MONTHS OF EACH YEAR
    val monthlyTemp = df
      .groupBy("year", "month")
      .agg(avg("temperature_2m_mean").as("avg_month_temp"))

    val w = Window.partitionBy("year").orderBy(col("avg_month_temp").desc)

    val hottestMonths = monthlyTemp
      .withColumn("rn", row_number().over(w))
      .filter(col("rn") === 1)
      .select("year", "month")

    val dfHottest = df.join(hottestMonths, Seq("year", "month"))

    val weeklyMaxTemp = dfHottest
      .groupBy("year", "month", "week")
      .agg(max("temperature_2m_max").as("weekly_max_temperature"))
      .orderBy("year", "week")


    // WRITE OUTPUT BACK TO HDFS
    val radiationOut = "hdfs://namenode:9000/output/radiation_percentage"
    val weeklyTempOut = "hdfs://namenode:9000/output/weekly_max_temp"

    radiationResult
      .write
      .mode("overwrite")
      .parquet(radiationOut)

    weeklyMaxTemp
      .write
      .mode("overwrite")
      .parquet(weeklyTempOut)

    println(s"Saved results:")
    println(s"- Radiation analysis → $radiationOut")
    println(s"- Weekly max temp    → $weeklyTempOut")

    spark.stop()
  }
}