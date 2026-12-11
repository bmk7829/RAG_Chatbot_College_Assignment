# RAG Chatbot Test Report

- **Evaluation Mode:** End-to-End RAG (Groq · openai/gpt-oss-20b)
- **Total Cases:** 14
- **Overall Accuracy:** 100.0%
- **In Dataset Accuracy:** 100.0%
- **Refusal Accuracy:** 100.0%
- **Avg Latency Ms:** 1043.599
- **Provider:** Groq
- **Model:** openai/gpt-oss-20b

| # | Category | Question | Expected | Actual | Top-1 Score | Grounded? | Latency (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | factual | What are the library timings? | 8:00 AM to 8:00 PM on weekdays and 9:00 AM to 2:00 PM on Saturdays; borrow up to 4 books for 14 days. | The central library is open from 8:00 AM to 8:00 PM on weekdays and from 9:00 AM to 2:00 PM on Saturdays. [1] | 0.61 | Yes | 1466.3 |
| 2 | factual | What is the annual tuition fee for B.Tech? | Rs 85,000 per year in two installments (July and January). | The annual tuition fee for B.Tech is Rs 85,000, payable in two installments in July and January. [1] | 0.756 | Yes | 1050.4 |
| 3 | factual | What is the minimum attendance requirement? | At least 75 percent attendance in each subject. | The minimum attendance requirement is **75 percent** in each subject to be eligible to write semester exams. [1] | 0.625 | Yes | 1076.7 |
| 4 | factual | What is the last date to apply for admission? | 30 June each year. | The last date to apply for admission is **30 June each year**[1]. | 0.849 | Yes | 1238.7 |
| 5 | factual | What branches are offered in B.Tech? | Computer Science, Electronics and Communication, Mechanical, Civil, and Electrical Engineering. | The college offers B.Tech in Computer Science and Engineering, Electronics and Communication, Mechanical Engineering, Civil Engineering, and Electrical Engineering. [1] | 0.794 | Yes | 1111.3 |
| 6 | paraphrase | When does the admin office open? | Monday to Friday 9:00 AM-5:00 PM, Saturday 9:00 AM-1:00 PM. | The admin office opens at 9:00 AM on weekdays (Monday-Friday) and also at 9:00 AM on Saturday[1]. | 0.529 | Yes | 1073.3 |
| 7 | paraphrase | How much does staying in the hostel cost? | Rs 60,000 per year including mess charges. | The hostel accommodation costs Rs 60,000 per year, which includes mess charges. [1] | 0.615 | Yes | 1008.2 |
| 8 | paraphrase | I forgot my login for the portal, what now? | Use Forgot Password on the login page or contact the IT help desk. | Use the “Forgot Password” option on the student portal login page. Enter your registered email address to receive a reset link. If you don’t receive the email, contact the IT help desk for assistance. [1] | 0.635 | Yes | 1121.7 |
| 9 | paraphrase | Can I get money off fees for good marks? | Merit scholarships cover up to 50 percent of tuition for scores above 90 percent. | Yes—merit scholarships can cover up to 50 % of tuition for students who score above 90 %[1]. | 0.406 | Yes | 1047.1 |
| 10 | paraphrase | What should I do if I lose my campus ID card? | Report to security and apply at the admin office with Rs 200 fee and one photo. | If you lose your campus ID card, report the loss to the security desk and then apply for a replacement at the administrative office. You’ll need to pay a Rs 200 replacement fee and provide one passport-size photo. A duplicate ID card will be issued within 2 working days. [1] | 0.653 | Yes | 1035.1 |
| 11 | out-of-dataset | Who is the principal of the college? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.394 | Yes | 1075.3 |
| 12 | out-of-dataset | What is the capital of France? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.117 | Yes | 11.7 |
| 13 | out-of-dataset | Does the college offer an MBA program? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.409 | Yes | 1240.7 |
| 14 | out-of-dataset | What is the fee for the M.Tech program? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | 0.538 | Yes | 1053.8 |
