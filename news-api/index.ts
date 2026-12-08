
const freenewsapi = process.env.FREE_NEWS_API;

async function freeNewsApi(topic: string): Promise<any> {
	const apiKey = process.env.FREENEWSAPI_KEY ?? "";

	try {
		const response = await fetch(
			`https://api.freenewsapi.io/v1/news?language=en&country=US&topic=${encodeURIComponent(topic)}&order_by=recent&offset=0`,
			{
				headers: {
					"x-api-key": apiKey,
				},
			}
		);

		if (!response.ok) {
			throw new Error(`HTTP Error: ${response.status}`);
		}

		return await response.json();
	} catch (error) {
		console.error("Failed to fetch news:", error);
		throw error; // Or return null if you want the caller to handle empty results
	}
}

async function worldNewsApi(): Promise<any> {
	const apiKey = process.env.WORLDNEWSAPI_KEY ?? "";

	try {
		const response = await fetch(
			`https://api.worldnewsapi.com/search-news?text=DreamWorks&language=en&text-match-indexes=title`,
			{
				headers: {
					"x-api-key": apiKey,
				},
			}
		);

		if (!response.ok) {
			throw new Error(`HTTP Error: ${response.status}`);
		}

		return await response.json();
	} catch (error) {
		console.error("Failed to fetch news:", error);
		throw error; // Or return null if you want the caller to handle empty results
	}
}

console.log(await worldNewsApi());