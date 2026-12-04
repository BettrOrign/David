
const freenewsapi = process.env.FREE_NEWS_API;

async function getNews() {
  try {
    const response = await fetch(
      'https://api.freenewsapi.io/v1/news?language=en&country=US&topic=technology&order_by=recent&offset=0',
      {
        headers: {
          'x-api-key': freenewsapi,
        },
      }
    );

    // Проверяем, успешен ли HTTP-статус (например, 200 OK)
    if (!response.ok) {
      throw new Error(`Ошибка HTTP: ${response.status}`);
    }

    // Преобразуем тело ответа в JSON
    const data = await response.json();
    console.log(data);
  } catch (error) {
    console.error('Не удалось загрузить новости:', error);
  }
}

getNews();
