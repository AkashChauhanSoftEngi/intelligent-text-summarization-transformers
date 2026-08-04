console.log("Application Loaded Successfully.");

function loadSample() {

    console.log("Load button clicked");

    const textarea = document.querySelector(
        "textarea[name='text']"
    );

    textarea.value = `
Artificial intelligence has transformed many industries by enabling machines to learn from data and perform complex tasks.

Natural language processing is a branch of artificial intelligence that focuses on understanding and generating human language.

Transformer based models such as BART, T5, and BERT have significantly improved NLP applications.

Text summarization models can automatically convert lengthy documents into concise summaries while preserving important information.
`;

}



function cleanText() {

    console.log("Clean button clicked");

    const textarea = document.querySelector(
        "textarea[name='text']"
    );

    textarea.value = "";

}