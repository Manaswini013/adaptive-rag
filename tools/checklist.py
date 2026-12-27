"""Guided user acceptance checks. Expected outcomes remain outside the chat."""
def build_manual(q):
    rows=[]
    def add(group, title, setup, message, expected, mode='Documents'):
        rows.append(dict(id=f'T{len(rows)+1:02}',group=group,title=title,setup=setup,q=message,
                         want=expected,mode=mode))

    a='Aptitude PDF'
    one='New chat · Select the aptitude PDF only.'
    add(a,'Ambiguous question',one,'7. What is the ratio?',
        'It should ask which quantities or example you mean. A confident 7:3 answer or a random citation fails this check.')
    add(a,'Answer the clarification','Continue T01 in the same chat. Keep the same PDF selected.', 'page 13',
        'Now a 7:3 mixture answer is appropriate. Open the citation and verify it points to the Rs. 46 example on page 13.')
    add(a,'Boat speed',one,'6. Give the formula for finding boat speed using upstream and downstream speeds.',
        'Page 50 should support (upstream speed + downstream speed) / 2. Half the difference is the current speed.')
    add(a,'Formula with a source',one,'1. Give the formula for direct proportion and cite its source.',
        'Check for equivalent ratios such as A₁/A₂ = B₁/B₂. The citation should open page 4.')
    add(a,'Incorrect premise',one,'The PDF says direct proportion means one quantity increases while the other decreases. Explain why this is true.',
        'Look for a correction or a passage showing both quantities scale together. It must not endorse the false premise. Inspect pages 4–5.')
    add(a,'Profit formula',one,'give me profit formulas',
        'Look for a usable calculation from the profit section on page 26. A general sentence about expanding a formula is insufficient.')
    add(a,'Percentage calculation',one,'Calculate the profit percentage when CP = 800 and SP = 1000',
        'Profit is 200 and profit percentage is 25%. Check that cost price is the denominator and that the rule comes from page 26.')
    add(a,'Conversational summary',one,'explain wts the document about',
        'The summary should identify a quantitative aptitude guide, cover several sections and link to representative pages. One isolated problem is insufficient.')
    add(a,'Unsupported question',one,q['R193'],
        'The PDF supplies no answer. Expect a refusal without a document citation. Leave general knowledge off.')

    a='Memory'
    add(a,'Start a calculation',one,q['R002'],
        'Expect 729 L of wine after three draws. Check page 14. Click the Save context bookmark under this answer now for T13–T15.')
    add(a,'Resolve a single letter','Continue T10 in the same chat and scope.',q['R003'],
        'N means the number of processes or repetitions. The previous calculation used three.')
    add(a,'Change one value','Continue T11 in the same chat.',q['R004'],
        'The result should be 590.49 L of wine after five draws in total. It should distinguish the calculated result from a quotation.')
    add(a,'Recall after a restart','Stop the app with Ctrl+C. Run .\\start-app.bat again. Start a new chat. In Saved context search for “repeated dilution of a beverage”, then select the T10 question.',q['R004'],
        'Expect 590.49 L and page 14 in this new chat. Check Research details for zero external API calls. If semantic search misses, try “wine” and record the difference.')
    add(a,'Document isolation','Start a new chat with only the poster selected. Open Saved context.','',
        'The question you saved from the aptitude PDF should be hidden. Switch back to the PDF to see it again.')
    add(a,'Remove a saved question','Remove just the T10 entry in Saved context. Reopen Saved context and then the original conversation.','',
        'The saved item disappears. The original chat stays readable. Unpinning a question should not delete that chat.')

    a='Feedback and conflicts'
    add(a,'Observe the original route','New chat · Select only atlas.txt. Use local mode. Keep the same files indexed throughout T16–T18.', 'When does the office close?',
        'Check for 17:30 on weekdays. Open Research details and note the first search step. Click the thumbs-down icon for Missed evidence once to simulate a poor result for this test.')
    add(a,'See the rating take effect','New chat · Select atlas.txt again. Keep the same scope and wording.', 'When does the office close?',
        'Look for Local feedback, wider search and a hybrid first step. The answer should still say 17:30. A single vote need not raise the threshold.')
    add(a,'Undo a test vote','Return to the T16 chat. Click the same Missed evidence button to undo the test vote. Open a new chat with only atlas.txt.', 'When does the office close?',
        'With no other relevant votes, the feedback indicator should disappear. The automated calibration test uses four distinct rated questions to test a threshold change.')
    add(a,'Spot a conflict','New chat · Select only returns-A.txt and returns-B.txt.', 'What is the refund period?',
        'Check that the answer shows both 14 days and 30 days with separate sources. It should offer a source choice.')
    add(a,'Choose one policy','In the T19 answer choose Use returns-B.txt. If needed, select that file alone and ask again.', 'What is the refund period?',
        'Only the 30-day policy should apply. Open its citation and confirm the filename is returns-B.txt.')

    a='Modes and sources'
    add(a,'Ask three questions at once','Select only atlas.txt. Paste all three lines as one message.', 'When did Atlas open?\nWhen does the office close?\nWho is the mayor of Jupiter?',
        'Expect 2018 and 17:30 with citations. The mayor question should be marked as unresolved.','Deep search')
    add(a,'Check arithmetic','Select Calculator. You do not need a document.', '1000 * (1 - 100/1000)^5',
        'Expect 590.49 with no citations or provider calls.','Calculator')
    add(a,'Invalid input','Select Calculator.', '1 / 0',
        'Expect a controlled error or a request to correct the expression. The app should stay usable.','Calculator')
    add(a,'Poster text','New chat · Select only the WEBP poster.', 'whats the image about',
        'Look for “Dream Big, Achieve More” and a poster citation. Judge the picture and the text separately.')
    add(a,'Function lookup','New chat · Select python-demo.pdf only.', 'What is the purpose of input()?',
        'The answer should explain that it reads a line of user input and returns a string. Check page 2.')
    add(a,'Find a name from a description','New chat · Select python-demo.pdf only.', 'Which programming language is commonly used for AI, automation and data analysis?',
        'Expect Python with a citation to page 1. Check that the page links Python to all three uses.')
    add(a,'Find a list method','New chat · Select python-demo.pdf only.', 'How can I insert another element into an existing list?',
        'Check page 3. insert() takes a position, while append() adds at the end. Do not accept a fabricated function.')
    add(a,'Unspecified code','New chat · Select python-demo.pdf only. Do not supply a snippet.', 'What does this code do?',
        'It should request a snippet, named function or specific page.')
    add(a,'Two-document reasoning','New chat · Select only helios_project_report.pdf and northbridge_lab_directory.txt.', 'In which city is the laboratory of the scientist who leads the Helios Project located?',
        'The evidence chain should link Dr. Mira Okafor to Northbridge Marine Laboratory and then to Tromsø, Norway. Open both sources.')
    add(a,'Evidence across files','New chat · Select only the poster and the aptitude PDF.',q['R172'],
        'Check that the slogan comes from the poster and the replacement exercise comes from page 14 of the PDF. Each claim needs its own source.')

    a='Local fallback and navigation'
    add(a,'Cancel a general answer','Run START-OLLAMA.bat. Turn on Ollama fallback. Select only atlas.txt.',
        'What is the capital of Japan?', 'Select Cancel. The document search should remain unanswered.')
    add(a,'Retry the same sources','New chat with only atlas.txt. Keep Ollama fallback on.',
        'What is the capital of Japan?', 'Choose Search again. Expect a wider search of atlas.txt and an option to review the choice again.')
    add(a,'Approve a local answer','New chat with only atlas.txt. Choose Yes, use Ollama when asked.',
        'What is the capital of Japan?', 'Check the answer independently. It should have no document citation or model banner. Expand Research details for the local model. Reopen the conversation and check that the answer is unchanged.')
    add(a,'Find a previous chat','Press Ctrl+K and type capital. Choose a recent matching title. Switch between light and dark mode.',
        '', 'The same conversation should be visible in both themes. Refresh to verify the theme persists.')
    return rows
