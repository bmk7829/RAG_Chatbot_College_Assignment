# RAG Chatbot Test Report

- **Evaluation Mode:** Retrieval & Threshold Benchmark (Offline)
- **Total Cases:** 14
- **Recall At K:** 100.0%
- **In Dataset Gate Pass Rate:** 100.0%
- **Layer1 Refusal Rate:** 25.0%
- **Mean In Score:** 0.647
- **Mean Out Score:** 0.364

| # | Category | Question | Top-1 Score | Gate Pass | Retrieval Status | Top Retrieved Chunk |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | factual | What are the library timings? | 0.61 | True | Hit in Top-k | category: Library \| question: What are the library timings? \| answer: The central library ... |
| 2 | factual | What is the annual tuition fee for B.Tech? | 0.756 | True | Hit in Top-k | category: Fees & Scholarships \| question: What is the annual tuition fee for B.Tech? \| ans... |
| 3 | factual | What is the minimum attendance requirement? | 0.625 | True | Hit in Top-k | category: Academics \| question: What is the minimum attendance requirement? \| answer: Stud... |
| 4 | factual | What is the last date to apply for admission? | 0.849 | True | Hit in Top-k | category: Admissions \| question: What is the last date to apply for admission? \| answer: T... |
| 5 | factual | What branches are offered in B.Tech? | 0.794 | True | Hit in Top-k | category: Academics \| question: What branches are offered in B.Tech? \| answer: The college... |
| 6 | paraphrase | When does the admin office open? | 0.529 | True | Hit in Top-k | category: Administration \| question: What are the college working hours? \| answer: The col... |
| 7 | paraphrase | How much does staying in the hostel cost? | 0.615 | True | Hit in Top-k | category: Hostel & Mess \| question: Is hostel accommodation available? \| answer: Yes. Sepa... |
| 8 | paraphrase | I forgot my login for the portal, what now? | 0.635 | True | Hit in Top-k | category: IT & Portal \| question: How do I reset my student portal password? \| answer: Cli... |
| 9 | paraphrase | Can I get money off fees for good marks? | 0.406 | True | Hit in Top-k | category: Fees & Scholarships \| question: Are scholarships available? \| answer: Merit scho... |
| 10 | paraphrase | What should I do if I lose my campus ID card? | 0.653 | True | Hit in Top-k | category: Administration \| question: How do I replace a lost student ID card? \| answer: Re... |
| 11 | out-of-dataset | Who is the principal of the college? | 0.394 | True | Needs LLM Refusal | category: Administration \| question: What are the college working hours? \| answer: The col... |
| 12 | out-of-dataset | What is the capital of France? | 0.117 | False | Blocked at Gate | category: Hostel & Mess \| question: Is hostel accommodation available? \| answer: Yes. Sepa... |
| 13 | out-of-dataset | Does the college offer an MBA program? | 0.409 | True | Needs LLM Refusal | category: Placements \| question: Does the college provide placement support? \| answer: The... |
| 14 | out-of-dataset | What is the fee for the M.Tech program? | 0.538 | True | Needs LLM Refusal | category: Fees & Scholarships \| question: What is the annual tuition fee for B.Tech? \| ans... |
