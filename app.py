from local_colorize.web import create_app


app = create_app()


if __name__ == "__main__":
    app.launch(inbrowser=True)
