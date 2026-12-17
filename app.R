library(shiny)
library(bslib)
library(mlr3)
library(mlr3pipelines)
library(mlr3torch)
library(torch)
library(mlr3learners)
library(ranger)
spam_pipeline <- readRDS("final_spam_pipeline.rds")
if (inherits(spam_pipeline, "Learner") && !is.null(spam_pipeline$unmarshal)) {
  try(spam_pipeline$unmarshal(), silent = TRUE)
}
spam_pipeline$predict_type <- "prob"
sample_emails <- read.csv("unseen_test_emails.csv")

extract_email_features <- function(text, template_row) {
  row <- template_row
  row[] <- 0
  
  n_chars <- max(nchar(text), 1)
  words <- unlist(strsplit(tolower(gsub("[^a-z0-9 ]", " ", text)), "\\s+"))
  words <- words[words != ""]
  n_words <- max(length(words), 1)
  
  word_cols <- names(row)[1:48]
  for (w in word_cols) {
    clean_w <- sub("^num", "", w)
    row[[w]] <- round((sum(words == clean_w) / n_words) * 100, 3)
  }
  
  row$charSemicolon     <- round((lengths(regmatches(text, gregexpr(";", text))) / n_chars) * 100, 3)
  row$charRoundbracket  <- round((lengths(regmatches(text, gregexpr("\\(", text))) / n_chars) * 100, 3)
  row$charSquarebracket <- round((lengths(regmatches(text, gregexpr("\\[", text))) / n_chars) * 100, 3)
  row$charExclamation   <- round((lengths(regmatches(text, gregexpr("!", text))) / n_chars) * 100, 3)
  row$charDollar        <- round((lengths(regmatches(text, gregexpr("\\$", text))) / n_chars) * 100, 3)
  row$charHash          <- round((lengths(regmatches(text, gregexpr("#", text))) / n_chars) * 100, 3)
  
  caps <- unlist(regmatches(text, gregexpr("[A-Z]+", text)))
  if (length(caps) > 0) {
    lens <- nchar(caps)
    row$capitalAve   <- round(mean(lens), 3)
    row$capitalLong  <- max(lens)
    row$capitalTotal <- sum(lens)
  } else {
    row$capitalAve   <- 1
    row$capitalLong  <- 0
    row$capitalTotal <- 0
  }
  return(row)
}

app_theme <- bs_theme(
  version = 5,
  bootswatch = "zephyr",
  primary = "#1E293B",
  secondary = "#3B82F6",
  success = "#10B981",
  danger = "#EF4444"
)

ui <- page_navbar(
  title = tags$span(icon("shield-halved"), tags$strong(" SpamShield AI")),
  theme = app_theme,
  navbar_options = navbar_options(bg = "#0F172A", theme = "dark"),
  
  # TAB 1: Live Text Scanner
  nav_panel(
    title = "Email Text Scanner",
    icon = icon("magnifying-glass"),
    layout_sidebar(
      sidebar = sidebar(
        width = 370,
        title = "Message Input",
        textAreaInput(
          "raw_email",
          "Paste email content:",
          rows = 6,
          value = "URGENT!! WIN FREE MONEY UGX NOW! Click here to remove debt and claim your FREE credit offer today!!!"
        ),
        layout_columns(
          actionButton("load_spam", "Load Spam Sample", class = "btn-outline-danger btn-sm"),
          actionButton("load_ham", "Load Clean Sample", class = "btn-outline-success btn-sm")
        ),
        hr(),
        actionButton("scan_text", "Scan Email", class = "btn-primary w-100", icon = icon("bolt"))
      ),
      layout_columns(
        col_widths = c(6, 6),
        value_box(
          title = "Classification Verdict",
          value = textOutput("text_class_out"),
          showcase = icon("shield-halved"),
          theme = "primary"
        ),
        value_box(
          title = "Spam Probability",
          value = textOutput("text_prob_out"),
          showcase = icon("chart-pie"),
          theme = "secondary"
        )
      ),
      card(
        card_header("Extracted Signal Features"),
        tableOutput("extracted_preview")
      )
    )
  ),
  
  # TAB 2: Feature Simulator
  nav_panel(
    title = "Feature Simulator",
    icon = icon("sliders"),
    layout_sidebar(
      sidebar = sidebar(
        width = 350,
        title = "Signal Parameters",
        sliderInput("charExclamation", "Exclamation Marks '!' (%):", min = 0, max = 5, value = 0.78, step = 0.05),
        sliderInput("charDollar", "Dollar Signs '$' (%):", min = 0, max = 3, value = 0.18, step = 0.05),
        sliderInput("free", "Keyword 'free' (%):", min = 0, max = 5, value = 0.32, step = 0.05),
        sliderInput("remove", "Keyword 'remove' (%):", min = 0, max = 5, value = 0.21, step = 0.05),
        sliderInput("capitalAve", "Avg Capital Run Length:", min = 1, max = 25, value = 3.75, step = 0.5),
        actionButton("run_sim", "Run Prediction", class = "btn-primary w-100")
      ),
      card(
        card_header("Posterior Class Probabilities"),
        verbatimTextOutput("sim_output"),
        plotOutput("sim_prob_bar", height = "250px")
      )
    )
  ),
  
  # TAB 3: Batch Evaluation
  nav_panel(
    title = "Batch Scoring",
    icon = icon("table"),
    layout_sidebar(
      sidebar = sidebar(
        width = 340,
        title = "Batch CSV Scoring",
        fileInput("file_upload", "Upload Feature CSV (57 cols)", accept = ".csv"),
        actionButton("run_default_test", "Score Unseen Test Batch (n=10)", class = "btn-secondary w-100")
      ),
      card(
        card_header("Batch Classification Results"),
        tableOutput("batch_results")
      )
    )
  )
)

server <- function(input, output, session) {
  
  observeEvent(input$load_spam, {
    updateTextAreaInput(session, "raw_email",
                        value = "CONGRATULATIONS! You have been selected for a FREE 1MUGX credit transfer! Call 000-857 NOW to receive your money! DO NOT DELAY!!!")
  })
  
  observeEvent(input$load_ham, {
    updateTextAreaInput(session, "raw_email",
                        value = "Hi Holyweek, please find attached the meeting notes and quarterly summary from our lab session yesterday.")
  })
  
  text_analysis <- eventReactive(input$scan_text, {
    feat_row <- extract_email_features(input$raw_email, sample_emails[1, , drop = FALSE])
    pred <- spam_pipeline$predict_newdata(feat_row)
    list(
      class = toupper(as.character(pred$response[1])),
      prob_spam = round(pred$prob[1, "spam"] * 100, 2),
      features = feat_row[, c("charExclamation", "charDollar", "free", "remove", "money", "capitalAve", "capitalLong")]
    )
  }, ignoreNULL = FALSE)
  
  output$text_class_out <- renderText({ text_analysis()$class })
  output$text_prob_out  <- renderText({ paste0(text_analysis()$prob_spam, "%") })
  output$extracted_preview <- renderTable({ text_analysis()$features })
  
  sim_res <- eventReactive(input$run_sim, {
    new_row <- sample_emails[1, , drop = FALSE]
    new_row$charExclamation <- input$charExclamation
    new_row$charDollar      <- input$charDollar
    new_row$free            <- input$free
    new_row$remove          <- input$remove
    new_row$capitalAve      <- input$capitalAve
    spam_pipeline$predict_newdata(new_row)
  }, ignoreNULL = FALSE)
  
  output$sim_output <- renderText({
    p_spam <- round(sim_res()$prob[1, "spam"] * 100, 2)
    paste0("Verdict         : ", toupper(as.character(sim_res()$response[1])),
           "\nSpam Prob       : ", p_spam, "%",
           "\nLegitimate Prob : ", round(100 - p_spam, 2), "%")
  })
  
  output$sim_prob_bar <- renderPlot({
    probs <- c(Legitimate = sim_res()$prob[1, "nonspam"], Spam = sim_res()$prob[1, "spam"])
    barplot(probs * 100, horiz = TRUE, xlim = c(0, 100),
            col = c("#10B981", "#EF4444"), border = NA,
            main = "Class Probability Distribution (%)", xlab = "Probability (%)")
    abline(v = 50, lty = 2, col = "#64748B")
  })
  
  batch_data <- reactiveVal(sample_emails)
  
  observeEvent(input$file_upload, {
    df <- read.csv(input$file_upload$datapath)
    if ("type" %in% names(df)) df$type <- NULL
    batch_data(df)
  })
  
  observeEvent(input$run_default_test, {
    batch_data(sample_emails)
  })
  
  output$batch_results <- renderTable({
    df <- batch_data()
    preds <- spam_pipeline$predict_newdata(df)
    data.frame(
      Email_ID    = paste0("Email_", seq_len(nrow(df))),
      Verdict     = toupper(as.character(preds$response)),
      Spam_Prob   = round(preds$prob[, "spam"], 4),
      Clean_Prob  = round(preds$prob[, "nonspam"], 4),
      Confidence  = paste0(round(pmax(preds$prob[, "spam"], preds$prob[, "nonspam"]) * 100, 1), "%")
    )
  })
}

shinyApp(ui = ui, server = server)
