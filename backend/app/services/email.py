"""
Email notification service using SendGrid.

Set SENDGRID_API_KEY and SENDGRID_FROM_EMAIL in environment to enable.
Falls back to console logging when SendGrid is not configured.
"""

from typing import Optional

from backend.app.config import SENDGRID_API_KEY, EMAIL_FROM, FRONTEND_URL


def send_completion_email(
    to_email: str,
    job_id: str,
    prompt: str,
    thumbnail_url: Optional[str] = None
) -> bool:
    """
    Send email notification when 3D model generation is complete.

    Args:
        to_email: Recipient email address
        job_id: Job ID for constructing viewer URL
        prompt: Original prompt (for context in email)
        thumbnail_url: Optional URL to thumbnail image

    Returns:
        True if email sent successfully, False otherwise
    """
    viewer_url = f"{FRONTEND_URL}/view/{job_id}"
    display_prompt = prompt[:100] + "..." if len(prompt) > 100 else prompt

    # If SendGrid not configured, log to console
    if not SENDGRID_API_KEY:
        print(f"\n{'='*60}")
        print(f"EMAIL (SendGrid not configured)")
        print(f"{'='*60}")
        print(f"To: {to_email}")
        print(f"Subject: Your 3D Model is Ready!")
        print(f"Prompt: {display_prompt}")
        print(f"View URL: {viewer_url}")
        print(f"{'='*60}\n")
        return True

    # Send via SendGrid
    from sendgrid import SendGridAPIClient
    from sendgrid.helpers.mail import Mail, Email, To, Content

    html_content = _build_completion_html(display_prompt, viewer_url, thumbnail_url)

    message = Mail(
        from_email=Email(EMAIL_FROM, "Text to 3D"),
        to_emails=To(to_email),
        subject="Your 3D Model is Ready!",
        html_content=Content("text/html", html_content)
    )

    try:
        sg = SendGridAPIClient(SENDGRID_API_KEY)
        response = sg.send(message)
        print(f"Email sent to {to_email}: status {response.status_code}")
        print(f"  Response body: {response.body}")
        print(f"  Response headers: {response.headers}")
        return response.status_code in (200, 201, 202)
    except Exception as e:
        print(f"Failed to send email to {to_email}: {e}")
        # Print more details if available
        if hasattr(e, 'body'):
            print(f"  Error body: {e.body}")
        if hasattr(e, 'status_code'):
            print(f"  Error status: {e.status_code}")
        import traceback
        traceback.print_exc()
        return False


def send_failure_email(
    to_email: str,
    job_id: str,
    prompt: str,
    error_message: str
) -> bool:
    """
    Send email notification when 3D model generation fails.

    Args:
        to_email: Recipient email address
        job_id: Job ID
        prompt: Original prompt
        error_message: Error description

    Returns:
        True if email sent successfully, False otherwise
    """
    display_prompt = prompt[:100] + "..." if len(prompt) > 100 else prompt

    # If SendGrid not configured, log to console
    if not SENDGRID_API_KEY:
        print(f"\n{'='*60}")
        print(f"EMAIL (SendGrid not configured)")
        print(f"{'='*60}")
        print(f"To: {to_email}")
        print(f"Subject: 3D Model Generation Failed")
        print(f"Prompt: {display_prompt}")
        print(f"Error: {error_message}")
        print(f"Job ID: {job_id}")
        print(f"{'='*60}\n")
        return True

    # Send via SendGrid
    from sendgrid import SendGridAPIClient
    from sendgrid.helpers.mail import Mail, Email, To, Content

    html_content = _build_failure_html(display_prompt, error_message)

    message = Mail(
        from_email=Email(EMAIL_FROM, "Text to 3D"),
        to_emails=To(to_email),
        subject="3D Model Generation Failed",
        html_content=Content("text/html", html_content)
    )

    try:
        sg = SendGridAPIClient(SENDGRID_API_KEY)
        response = sg.send(message)
        print(f"Failure email sent to {to_email}: status {response.status_code}")
        print(f"  Response body: {response.body}")
        print(f"  Response headers: {response.headers}")
        return response.status_code in (200, 201, 202)
    except Exception as e:
        print(f"Failed to send failure email to {to_email}: {e}")
        # Print more details if available
        if hasattr(e, 'body'):
            print(f"  Error body: {e.body}")
        if hasattr(e, 'status_code'):
            print(f"  Error status: {e.status_code}")
        import traceback
        traceback.print_exc()
        return False


def _build_completion_html(display_prompt: str, viewer_url: str, thumbnail_url: Optional[str] = None) -> str:
    """Build HTML content for completion email."""
    thumbnail_html = ""
    if thumbnail_url:
        thumbnail_html = f'''
        <div style="margin: 20px 0;">
            <img src="{thumbnail_url}" alt="3D Model Preview"
                 style="max-width: 400px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.1);">
        </div>
        '''

    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
    </head>
    <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                 line-height: 1.6; color: #333; max-width: 600px; margin: 0 auto; padding: 20px;">
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    color: white; padding: 30px; border-radius: 12px 12px 0 0; text-align: center;">
            <h1 style="margin: 0; font-size: 24px;">Your 3D Model is Ready!</h1>
        </div>

        <div style="background: #f8f9fa; padding: 30px; border-radius: 0 0 12px 12px;">
            <p style="font-size: 16px; margin-top: 0;">
                Great news! Your 3D model has been generated and is ready to view.
            </p>

            <div style="background: white; padding: 15px; border-radius: 8px; margin: 20px 0;
                        border-left: 4px solid #667eea;">
                <strong>Your prompt:</strong><br>
                <em>"{display_prompt}"</em>
            </div>

            {thumbnail_html}

            <div style="text-align: center; margin: 30px 0;">
                <a href="{viewer_url}"
                   style="display: inline-block; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                          color: white; padding: 15px 40px; text-decoration: none; border-radius: 8px;
                          font-weight: bold; font-size: 16px; box-shadow: 0 4px 15px rgba(102,126,234,0.4);">
                    View Your 3D Model
                </a>
            </div>

            <p style="font-size: 14px; color: #666;">
                Click the button above to view your model in 3D. You can rotate it,
                zoom in, and explore it from any angle.
            </p>

            <hr style="border: none; border-top: 1px solid #ddd; margin: 30px 0;">

            <p style="font-size: 12px; color: #999; margin-bottom: 0;">
                If the button doesn't work, copy and paste this link into your browser:<br>
                <a href="{viewer_url}" style="color: #667eea; word-break: break-all;">{viewer_url}</a>
            </p>
        </div>

        <div style="text-align: center; padding: 20px; color: #999; font-size: 12px;">
            <p>Powered by Text to 3D</p>
        </div>
    </body>
    </html>
    '''


def _build_failure_html(display_prompt: str, error_message: str) -> str:
    """Build HTML content for failure email."""
    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
    </head>
    <body style="font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
                 line-height: 1.6; color: #333; max-width: 600px; margin: 0 auto; padding: 20px;">
        <div style="background: linear-gradient(135deg, #e53935 0%, #d32f2f 100%);
                    color: white; padding: 30px; border-radius: 12px 12px 0 0; text-align: center;">
            <h1 style="margin: 0; font-size: 24px;">Generation Failed</h1>
        </div>

        <div style="background: #f8f9fa; padding: 30px; border-radius: 0 0 12px 12px;">
            <p style="font-size: 16px; margin-top: 0;">
                Unfortunately, we weren't able to generate a 3D model from your description.
            </p>

            <div style="background: white; padding: 15px; border-radius: 8px; margin: 20px 0;
                        border-left: 4px solid #667eea;">
                <strong>Your prompt:</strong><br>
                <em>"{display_prompt}"</em>
            </div>

            <div style="background: #ffebee; padding: 15px; border-radius: 8px; margin: 20px 0;
                        border-left: 4px solid #e53935;">
                <strong>Error:</strong><br>
                {error_message}
            </div>

            <p style="font-size: 14px; color: #666;">
                Try simplifying your description or using different words. Simple, solid objects
                tend to work best.
            </p>

            <hr style="border: none; border-top: 1px solid #ddd; margin: 30px 0;">

            <p style="font-size: 12px; color: #999; margin-bottom: 0;">
                If you continue to experience issues, please try again with a different prompt.
            </p>
        </div>

        <div style="text-align: center; padding: 20px; color: #999; font-size: 12px;">
            <p>Powered by Text to 3D</p>
        </div>
    </body>
    </html>
    '''
